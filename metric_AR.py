"""Compare body and face aspect ratios between reference and corrected frames."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from frames import IMAGE_SUFFIXES, frame_order, read_frame


def compute_iou(box1, box2):
    """Return the intersection over union of two bounding boxes."""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    x_left = max(x1_1, x1_2)
    y_top = max(y1_1, y1_2)
    x_right = min(x2_1, x2_2)
    y_bottom = min(y2_1, y2_2)

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - intersection_area

    return intersection_area / union_area if union_area > 0 else 0.0


CONFIG = {
    "YOLO_CONF": 0.5,
    "MIN_AREA": 1000,
    "IOU_THRESHOLD": 0.5,
    "CHANGE_THRESH1": 0.05,
    "CHANGE_THRESH2": 0.10
}


def detect_objects(frame, model):
    """Return class-zero detections above the minimum box area."""
    results = model(frame, conf=CONFIG["YOLO_CONF"])
    humans = []

    for result in results:
        if result.boxes is None:
            continue
        for box in result.boxes:
            if int(box.cls[0]) != 0:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w = x2 - x1
            h = y2 - y1
            area = w * h

            if area < CONFIG["MIN_AREA"]:
                continue

            aspect_ratio = h / w if w > 1e-3 else 0.0
            humans.append({
                "box": [x1, y1, x2, y2],
                "aspect_ratio": aspect_ratio,
                "area": area
            })
    return humans


def match_objects(gt_humans, pred_humans):
    """Match detections between reference and corrected frames by IoU."""
    if not gt_humans or not pred_humans:
        return []

    iou_matrix = np.zeros((len(gt_humans), len(pred_humans)), dtype=np.float32)
    for i, gt_h in enumerate(gt_humans):
        for j, pred_h in enumerate(pred_humans):
            iou_matrix[i, j] = compute_iou(gt_h["box"], pred_h["box"])

    row_ind, col_ind = linear_sum_assignment(-iou_matrix)
    matches = []
    for i, j in zip(row_ind, col_ind):
        if iou_matrix[i, j] >= CONFIG["IOU_THRESHOLD"]:
            matches.append({
                "gt_idx": i,
                "pred_idx": j,
                "iou": iou_matrix[i, j],
                "gt_ar": gt_humans[i]["aspect_ratio"],
                "pred_ar": pred_humans[j]["aspect_ratio"]
            })
    return matches


def calculate_ar_change(gt_ar, pred_ar):
    """Return absolute and relative changes in aspect ratio."""
    if gt_ar < 1e-3:
        return 0.0, 0.0
    abs_change = abs(pred_ar - gt_ar)
    rel_change = abs_change / gt_ar
    return abs_change, rel_change


def format_statistics(stats):
    lines = [f"Paired frames: {stats['frames']}", f"Matched detections: {stats['matches']}"]
    matches = stats["matches"]
    if not matches:
        lines.append("Aspect-ratio statistics: N/A (no matched detections)")
    else:
        lines.extend([
            f"Mean absolute change: {stats['abs_change'] / matches:.4f}",
            f"Mean relative change: {stats['rel_change'] / matches:.2%}",
            f"At or above 5% change: {stats['at_least_5pct'] / matches:.2%}",
            f"At or above 10% change: {stats['at_least_10pct'] / matches:.2%}",
        ])
    return "\n".join(lines)


def analyze_aspect_ratio(data_root, pred_folder, out_root, models):
    summaries = {kind: [] for kind in models}
    totals = {kind: Counter() for kind in models}

    for sequence in sorted(data_root.iterdir()):
        gt_dir = sequence / "gt"
        pred_dir = sequence / pred_folder
        if not (gt_dir.is_dir() and pred_dir.is_dir()):
            continue

        gt_images = {p.name for p in gt_dir.iterdir()
                     if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
        pred_images = {p.name for p in pred_dir.iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES}
        common_images = sorted(gt_images & pred_images, key=lambda name: (frame_order(name), name))
        if not common_images:
            continue

        sequence_stats = {kind: Counter(frames=len(common_images)) for kind in models}
        for name in common_images:
            gt_frame = read_frame(gt_dir / name)
            pred_frame = read_frame(pred_dir / name)
            if gt_frame is None or pred_frame is None:
                continue

            for kind, model in models.items():
                gt_objects = detect_objects(gt_frame, model)
                pred_objects = detect_objects(pred_frame, model)
                stats = sequence_stats[kind]
                for match in match_objects(gt_objects, pred_objects):
                    abs_change, rel_change = calculate_ar_change(match["gt_ar"], match["pred_ar"])
                    stats["matches"] += 1
                    stats["abs_change"] += abs_change
                    stats["rel_change"] += rel_change
                    stats["at_least_5pct"] += rel_change >= CONFIG["CHANGE_THRESH1"]
                    stats["at_least_10pct"] += rel_change >= CONFIG["CHANGE_THRESH2"]

        for kind, stats in sequence_stats.items():
            summaries[kind].append(f"[{sequence.name}]\n{format_statistics(stats)}")
            totals[kind].update(stats)

    report_dir = out_root / pred_folder
    report_dir.mkdir(parents=True, exist_ok=True)
    for kind, stats in totals.items():
        report = report_dir / f"{kind}_aspect_ratio_summary.txt"
        global_summary = f"[GLOBAL_SUMMARY]\nSequences: {len(summaries[kind])}\n{format_statistics(stats)}"
        sections = [f"{kind.title()} aspect-ratio evaluation: {pred_folder}", *summaries[kind], global_summary]
        report.write_text("\n\n".join(sections) + "\n", encoding="utf-8")
        print(f"{kind}: {stats['matches']} matches\n{global_summary}\nReport: {report}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--body_model_path", type=Path, required=True)
    parser.add_argument("--face_model_path", "--yolo_model_path", type=Path, required=True)
    parser.add_argument("--pred_folder", default="fastvc")
    parser.add_argument("--out_root", type=Path, required=True)
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"Data directory does not exist: {args.data_root}")

    detector_paths = {"body": args.body_model_path, "face": args.face_model_path}
    for kind, path in detector_paths.items():
        if not path.is_file():
            parser.error(f"{kind.title()} YOLO checkpoint does not exist: {path}")

    from ultralytics import YOLO

    models = {kind: YOLO(str(path)) for kind, path in detector_paths.items()}
    analyze_aspect_ratio(args.data_root, args.pred_folder, args.out_root, models)


if __name__ == "__main__":
    main()
