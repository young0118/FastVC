# FastVC

FastVC corrects perspective distortion in wide-angle portrait videos.

## Demo

https://github.com/user-attachments/assets/c9a7d42e-ea8d-4db1-b522-e85c9aab14c5

## Weights and data

Place the checkpoint at `model/model.pth`. [Download model.pth from ModelScope](https://modelscope.cn/models/youngsome/FastVC/resolve/49e7e78c/model.pth) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

Extract `FastVC-Test.tar` in the top-level `FastVC/` folder to run inference and evaluate temporal stability. [Download the test set from ModelScope](https://modelscope.cn/datasets/youngsome/FastVC-Test/resolve/ce2f10d3a8af74b32aed5f6e0eef7f61b92f19cd/FastVC-Test.tar).

To use your own data, put each sequence in its own folder, with at least three consecutive JPG, JPEG, or PNG frames in `input/`. For aspect-ratio evaluation, put reference frames with matching filenames in `gt/`.

```text
FastVC/
├── test.py
├── model/
│   └── model.pth
└── data/
    └── <sequence>/
        ├── input/
        └── gt/    # Only needed for aspect-ratio evaluation
```

## Inference

- **Tested environment** · Python 3.8.20 · PyTorch 2.4.1 · Torchvision 0.19.1

Run from the repository root.

```sh
python -m pip install -r requirements.txt
python test.py
```

[`test.py`](test.py) saves corrected frames to `data/<sequence>/fastvc/` and a preview to `data/<sequence>/fastvc.mp4`.

## Evaluation

[`metric_AR.py`](metric_AR.py) compares the corrected and reference frames and writes separate body and face aspect-ratio reports under `results/aspect_ratio/fastvc/`. Pass the paths to your body and face YOLO weights. Each detector should use class ID 0 for its target.

```sh
python metric_AR.py --data_root data --body_model_path model/yolo11m-seg.pt --face_model_path model/yolov11m-face.pt --out_root results/aspect_ratio
```

[`Metric_Stability.py`](Metric_Stability.py) measures temporal stability from the corrected frames and writes `results/stability/fastvc_stability.txt`.

```sh
python Metric_Stability.py --data_root data --out_root results/stability
```

## Citation

If you find our work helpful, you can cite it using the BibTeX below.

```bibtex
@article{nie2026fastvc,
  title   = {Distortion-Aware Spatiotemporal Learning for Real-Time Wide-Angle Video Rectification},
  author  = {Nie, Lang and Yang, Yihan and Nie, Wenbo and Zhu, Hongguang and Wei, Yang and Lin, Chunyu and Xiao, Bin},
  journal = {arXiv preprint arXiv:2610.32500},
  year    = {2026},
  url     = {https://arxiv.org/abs/2610.32500}
}
```
