"""Run three-frame FastVC inference on folders of video frames."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from frames import frame_windows
from network import CoupledTPS_PortraitNet


@torch.inference_mode()
def run_inference(model, test_path, pred_folder, device):
    processed = 0
    for sequence in sorted(test_path.iterdir()):
        input_dir = sequence / "input"
        if not input_dir.is_dir():
            continue

        output_dir = sequence / pred_folder
        video_path = sequence / f"{pred_folder}.mp4"
        video_writer = None
        try:
            for name, frame, window in frame_windows(input_dir):
                flow, _ = model(window.unsqueeze(0).to(device))
                flow = flow[0].permute(1, 2, 0).cpu().numpy()
                height, width = frame.shape[:2]
                scale_x = width / flow.shape[1]
                scale_y = height / flow.shape[0]
                flow_x = cv2.resize(flow[..., 0], (width, height)) * scale_x
                flow_y = cv2.resize(flow[..., 1], (width, height)) * scale_y
                xs, ys = np.meshgrid(
                    np.arange(width, dtype=np.float32),
                    np.arange(height, dtype=np.float32),
                )
                corrected = cv2.remap(
                    frame, xs + flow_x, ys + flow_y,
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(127, 127, 127),
                )

                if video_writer is None:
                    output_dir.mkdir(exist_ok=True)
                    video_writer = cv2.VideoWriter(
                        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height)
                    )
                    if not video_writer.isOpened():
                        raise OSError(f"Cannot open video writer for {video_path}")

                ok, encoded = cv2.imencode(Path(name).suffix, corrected)
                if not ok:
                    raise OSError(f"Cannot encode frame {name}")
                encoded.tofile(output_dir / name)
                video_writer.write(corrected)
                processed += 1
        finally:
            if video_writer is not None:
                video_writer.release()

    return processed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    project_root = Path(__file__).resolve().parent
    parser.add_argument("--test_path", type=Path, default=project_root / "data",
                        help="Video frame dataset (default: data from this script)")
    default_model = project_root / "model" / "epoch090_model.pth"
    parser.add_argument("--model_path", type=Path, default=default_model,
                        help="FastVC checkpoint (default: model/epoch090_model.pth from this script)")
    parser.add_argument("--pred_folder", default="fastvc")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA device index, or -1 for CPU")
    parser.add_argument("--nta_depth", type=int, default=1, help="Number of NTA layers in the checkpoint")
    args = parser.parse_args()

    if not args.test_path.is_dir():
        parser.error(f"Test directory does not exist: {args.test_path}")
    if not args.model_path.is_file():
        parser.error(f"Checkpoint does not exist: {args.model_path}")
    if args.nta_depth < 1:
        parser.error("--nta_depth must be at least 1")
    if (Path(args.pred_folder).name != args.pred_folder
            or args.pred_folder.lower() in {"", ".", "..", "input", "gt"}):
        parser.error("--pred_folder must be a directory name distinct from input and gt")

    use_cuda = args.gpu >= 0 and torch.cuda.is_available()
    device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=True)
    model = CoupledTPS_PortraitNet(control_point_device=device, nta_depth=args.nta_depth)
    model.load_state_dict(checkpoint.get("model", checkpoint))
    model.to(device).eval()
    processed = run_inference(model, args.test_path, args.pred_folder, device)
    if not processed:
        parser.error("No sequence contains three consecutive readable frames")
    print(f"Corrected {processed} frames")


if __name__ == "__main__":
    main()
