from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


ImageLike = Image.Image | np.ndarray | str | Path


def load_rgb_image(image: ImageLike, image_size: int = 256) -> np.ndarray:
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image).convert("RGB")
    elif isinstance(image, Image.Image):
        pil_img = image.convert("RGB")
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.shape[-1] == 4:
            arr = arr[..., :3]
        pil_img = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    pil_img = pil_img.resize((image_size, image_size), Image.BILINEAR)
    return np.asarray(pil_img, dtype=np.uint8)


def make_edge_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(gray, threshold1=60, threshold2=160)
    return edges.astype(np.float32) / 255.0


def make_texture_map(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    lap = np.abs(lap)
    if lap.max() > 0:
        lap = lap / lap.max()
    return lap.astype(np.float32)


def rgb_to_float(rgb: np.ndarray) -> np.ndarray:
    return rgb.astype(np.float32) / 255.0


def prepare_modalities(image: ImageLike, image_size: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = load_rgb_image(image, image_size=image_size)
    edge = make_edge_map(rgb)
    texture = make_texture_map(rgb)
    rgb_float = rgb_to_float(rgb)
    return rgb_float, edge, texture
