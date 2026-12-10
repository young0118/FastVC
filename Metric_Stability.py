# Based on: https://github.com/jinsc37/DIFRINT/blob/master/metrics.py

import argparse
from pathlib import Path
import numpy as np
import cv2

from frames import IMAGE_SUFFIXES, frame_order, read_frame

class KltTracker:
    """Track FAST keypoints with Lucas-Kanade optical flow."""

    def __init__(self):
        self.detector = cv2.FastFeatureDetector_create()

    def track_features(self, src, dst):
        src_gray = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
        dst_gray = cv2.cvtColor(dst, cv2.COLOR_BGR2GRAY)

        kp_src = self.detector.detect(src_gray, None)
        kp_src = np.float32([kp.pt for kp in kp_src]).reshape(-1, 1, 2)
        if not len(kp_src):
            return kp_src, kp_src
        kp_dst, status, _ = cv2.calcOpticalFlowPyrLK(
            src_gray, dst_gray, kp_src, None, winSize=(17, 17), maxLevel=4,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.1),
        )
        if kp_dst is None or status is None:
            return kp_src[:0], kp_src[:0]
        good = status.ravel() == 1
        return kp_src[good].reshape(-1, 2), kp_dst[good].reshape(-1, 2)


def metrics(pred_dir, save_path, subdir):
    image_paths = sorted(
        (p for p in Path(pred_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: (frame_order(p.name), p.name),
    )
    tracker = KltTracker()
    Pt = np.eye(3)
    P_seq = [Pt.copy()]

    current_frame = None
    for path in image_paths:
        previous_frame, current_frame = current_frame, read_frame(path)
        if previous_frame is None or current_frame is None:
            continue
        pts_src, pts_dst = tracker.track_features(previous_frame, current_frame)
        if len(pts_src) < 4:
            continue
        transform, _ = cv2.findHomography(pts_src, pts_dst, cv2.RANSAC)
        if transform is not None:
            Pt = Pt @ transform
            P_seq.append(Pt.copy())


    # Make 1D temporal signals
    P_seq_t = []
    P_seq_r = []

    for Mp in P_seq:
        transRecovered = np.sqrt(Mp[0, 2]**2 + Mp[1, 2]**2)
        # Based on https://math.stackexchange.com/questions/78137/decomposition-of-a-nonsquare-affine-matrix
        thetaRecovered = np.arctan2(Mp[1, 0], Mp[0, 0]) * 180 / np.pi
        P_seq_t.append(transRecovered)
        P_seq_r.append(thetaRecovered)

    # FFT
    fft_t = np.fft.fft(P_seq_t)
    fft_r = np.fft.fft(P_seq_r)
    fft_t = np.abs(fft_t)**2
    fft_r = np.abs(fft_r)**2

    fft_t = np.delete(fft_t, 0)
    fft_r = np.delete(fft_r, 0)
    fft_t = fft_t[:len(fft_t)//2]
    fft_r = fft_r[:len(fft_r)//2]

    total_t = np.sum(fft_t)
    total_r = np.sum(fft_r)
    SS_t = np.sum(fft_t[:5]) / total_t if total_t else np.nan
    SS_r = np.sum(fft_r[:5]) / total_r if total_r else np.nan

    avg_score = (SS_t + SS_r) / 2
    print('\n')
    save_content = f"{subdir}\n"
    save_content += f"Stability Score (Avg, Trans, Rot):\n{avg_score:.4f} | {SS_t:.4f} | {SS_r:.4f}\n"
    save_content += f"Prediction Directory: {pred_dir}\n"
    save_content += f"Total Frames Processed: {len(image_paths)}\n"

    # Write the per-sequence score.
    with open(save_path, "a", encoding="utf-8") as f:
        f.write(save_content)
    print(f"\nSaved sequence score to {save_path}")

    print('***Stability Score (Avg, Trans, Rot):')
    print(f"{avg_score:.4f} | {SS_t:.4f} | {SS_r:.4f}")
    return avg_score, SS_t, SS_r


def main():
    parser = argparse.ArgumentParser(description="Measure temporal stability of corrected frames.")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--pred_folder", default="fastvc")
    parser.add_argument("--out_root", type=Path, required=True)
    args = parser.parse_args()
    if not args.data_root.is_dir():
        parser.error(f"Data directory does not exist: {args.data_root}")

    pred_dirs = sorted(
        sequence / args.pred_folder for sequence in args.data_root.iterdir()
        if (sequence / args.pred_folder).is_dir()
    )
    if not pred_dirs:
        parser.error(f"No prediction directories named {args.pred_folder}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    report = args.out_root / f"{args.pred_folder}_stability.txt"
    report.write_text("", encoding="utf-8")
    scores = []
    for pred_dir in pred_dirs:
        score = metrics(pred_dir, report, pred_dir.parent.name)
        if np.isfinite(score).all():
            scores.append(score)

    with report.open("a", encoding="utf-8") as output:
        if scores:
            avg, translation, rotation = np.mean(scores, axis=0)
            output.write(
                f"\nMean over {len(scores)} sequences (Avg, Trans, Rot): "
                f"{avg:.4f} | {translation:.4f} | {rotation:.4f}\n"
            )
        else:
            output.write("\nNo sequences with a finite stability score.\n")
    print(f"Saved stability report to {report}")


if __name__ == "__main__":
    main()
