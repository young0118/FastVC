# FastVC inference and evaluation

## Installation

Run these commands from this directory in a Python 3.8–3.12 environment.
Install the matching PyTorch and Torchvision builds for your device first.
The reference GPU run used Python 3.8 and the CUDA 11.8 builds.

On Windows and Linux, choose one of these commands for the PyTorch pair.
See the [PyTorch installation matrix](https://docs.pytorch.org/get-started/previous-versions/#v241).

**NVIDIA GPU (CUDA 11.8)**

```sh
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
```

**CPU**

```sh
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies for inference and both evaluation scripts.
The requirements file selects NumPy and SciPy versions for your Python version.

```sh
python -m pip install -r requirements.txt
```

## Inference

The FastVC checkpoint is distributed separately. Place `epoch090_model.pth`
at `model/epoch090_model.pth`. It is for the three-frame PixelShuffle network
with 172 TPS control points. Pass `--model_path` to use a different location.

Organize the data as `data/<sequence>/input/<frame>`. Pass `--test_path`
to use a different data directory. For spatial evaluation, place reference
frames with matching names under `data/<sequence>/gt/`.

```sh
python test.py
```

FastVC runs one forward pass per three-frame sliding window to correct its last frame.
The script keeps that frame's original filename in `data/<sequence>/fastvc/`
and writes a 30 fps preview to `data/<sequence>/fastvc.mp4`.
Pass `--gpu -1` to use the CPU explicitly.

NST uses two NSA layers and one NTA layer by default. To run a checkpoint
trained with stacked NTA layers, pass the matching depth, for example
`--nta_depth 2`. Use the default depth for the original FastVC checkpoint.

## Evaluation

The aspect-ratio benchmark takes both a body detector (for example,
`yolo11m-seg.pt`) and a face detector (`yolov11m-face.pt`). It reports both
metrics from the same paired reference and corrected frames.

```sh
python metric_AR.py --data_root data --body_model_path weights/yolo11m-seg.pt --face_model_path weights/yolov11m-face.pt --out_root results/spatial
python Metric_Stability.py --data_root data --out_root results/stability
```

For the default prediction folder, the benchmark writes
`results/spatial/fastvc/body_aspect_ratio_summary.txt` and
`results/spatial/fastvc/face_aspect_ratio_summary.txt`.

Use the same `--pred_folder` value for inference and evaluation if you change
the default prediction folder name.
