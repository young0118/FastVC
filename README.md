# FastVC inference and evaluation

## Demo

https://github.com/user-attachments/assets/c9a7d42e-ea8d-4db1-b522-e85c9aab14c5

[Download the original demo (MP4, 115 MB)](https://github.com/young0118/FastVC/releases/download/demo-video/Appendix-new.mp4)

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

Place the downloaded checkpoint at `model/model.pth`. Pass `--model_path`
to use a different location. [Download model.pth from ModelScope](https://modelscope.cn/models/youngsome/FastVC/resolve/49e7e78c/model.pth).

The checkpoint is available under the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/).

Organize the data as `data/<sequence>/input/<frame>`. Pass `--test_path`
to use a different data directory. For spatial evaluation, place reference
frames with matching names under `data/<sequence>/gt/`.

```sh
python test.py
```

The script saves corrected frames with their original filenames in
`data/<sequence>/fastvc/` and writes a preview to `data/<sequence>/fastvc.mp4`.
Pass `--gpu -1` to use the CPU explicitly.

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
