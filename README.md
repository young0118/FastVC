# FastVC

FastVC corrects perspective distortion in wide-angle portrait videos.

## Demo

https://github.com/user-attachments/assets/c9a7d42e-ea8d-4db1-b522-e85c9aab14c5

[Download the original demo (MP4, 115 MB)](https://github.com/young0118/FastVC/releases/download/demo-video/Appendix-new.mp4)

## Weights

Place the checkpoint at `model/model.pth`. [Download model.pth from ModelScope](https://modelscope.cn/models/youngsome/FastVC/resolve/49e7e78c/model.pth).

The checkpoint is available under the [CC BY-NC 4.0 license](https://creativecommons.org/licenses/by-nc/4.0/).

## Usage

Install dependencies with `python -m pip install -r requirements.txt`.

- [`test.py`](test.py) corrects video frames. Put input frames in `data/<sequence>/input/` and run `python test.py`. It saves corrected frames and a preview video alongside the input folder.
- [`metric_AR.py`](metric_AR.py) measures body and face aspect-ratio errors in one run. It uses body and face detectors and reference frames from `data/<sequence>/gt/`.
- [`Metric_Stability.py`](Metric_Stability.py) measures temporal stability across the corrected frames.
