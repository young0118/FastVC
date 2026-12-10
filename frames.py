"""Read and order video frames for inference and evaluation."""

import re

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def frame_order(name):
    return tuple(
        int(part) if index % 2 else part.lower()
        for index, part in enumerate(re.split(r"(\d+)", name))
    )


def read_frame(path):
    contents = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(contents, cv2.IMREAD_COLOR) if contents.size else None


def frame_windows(input_dir):
    """Yield three consecutive BGR frames and the original final frame."""
    import torch

    paths = sorted(
        (path for path in input_dir.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: (frame_order(path.name), path.name),
    )
    window = []
    for path in paths:
        frame = read_frame(path)
        if frame is None:
            print(f"Skipping unreadable frame {path}")
            window.clear()
            continue

        resized = cv2.resize(frame, (512, 384), interpolation=cv2.INTER_AREA)
        normalized = (resized / 127.5) - 1.0
        window.append(torch.from_numpy(normalized).permute(2, 0, 1).float())
        if len(window) == 3:
            yield path.name, frame, torch.stack(window)
            window.pop(0)
