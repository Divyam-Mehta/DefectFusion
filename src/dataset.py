from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .preprocessing import prepare_modalities

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class MVTecDataset(Dataset):
    """Dataset loader for MVTec.

    Training uses only train/good images.
    Testing uses all test images and optional ground-truth masks.
    """

    def __init__(
        self,
        data_root: str | Path,
        category: str,
        split: str = "train",
        image_size: int = 256,
        max_samples: Optional[int] = None,
    ):
        self.data_root = Path(data_root)
        self.category = category
        self.split = split
        self.image_size = image_size
        self.category_dir = self.data_root / category
        if not self.category_dir.exists():
            raise FileNotFoundError(f"Could not find category directory: {self.category_dir}")

        self.samples: List[dict] = []
        if split == "train":
            good_dir = self.category_dir / "train" / "good"
            if not good_dir.exists():
                raise FileNotFoundError(f"Missing training folder: {good_dir}")
            for img_path in sorted(good_dir.rglob("*")):
                if img_path.suffix.lower() in VALID_EXTENSIONS:
                    self.samples.append({
                        "image_path": img_path,
                        "label": 0,
                        "defect_type": "good",
                        "mask_path": None,
                    })
        elif split == "test":
            test_root = self.category_dir / "test"
            gt_root = self.category_dir / "ground_truth"
            if not test_root.exists():
                raise FileNotFoundError(f"Missing test folder: {test_root}")
            for defect_dir in sorted(test_root.iterdir()):
                if not defect_dir.is_dir():
                    continue
                defect_type = defect_dir.name
                for img_path in sorted(defect_dir.rglob("*")):
                    if img_path.suffix.lower() not in VALID_EXTENSIONS:
                        continue
                    if defect_type == "good":
                        mask_path = None
                        label = 0
                    else:
                        mask_candidate = gt_root / defect_type / f"{img_path.stem}_mask{img_path.suffix}"
                        if not mask_candidate.exists():
                            png_candidate = gt_root / defect_type / f"{img_path.stem}_mask.png"
                            mask_candidate = png_candidate if png_candidate.exists() else None
                        mask_path = mask_candidate
                        label = 1
                    self.samples.append({
                        "image_path": img_path,
                        "label": label,
                        "defect_type": defect_type,
                        "mask_path": mask_path,
                    })
        else:
            raise ValueError("split must be 'train' or 'test'")

        if max_samples is not None:
            self.samples = self.samples[: max_samples]

        if not self.samples:
            raise RuntimeError(f"No samples found for split={split} in {self.category_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_mask(self, mask_path: Optional[Path]) -> np.ndarray:
        if mask_path is None:
            return np.zeros((self.image_size, self.image_size), dtype=np.float32)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return np.zeros((self.image_size, self.image_size), dtype=np.float32)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.float32)
        return mask

    def __getitem__(self, index: int):
        sample = self.samples[index]
        rgb, edge, texture = prepare_modalities(sample["image_path"], image_size=self.image_size)
        mask = self._load_mask(sample["mask_path"]) if self.split == "test" else np.zeros((self.image_size, self.image_size), dtype=np.float32)

        return {
            "rgb": torch.from_numpy(rgb.transpose(2, 0, 1)).float(),
            "edge": torch.from_numpy(edge[None, ...]).float(),
            "texture": torch.from_numpy(texture[None, ...]).float(),
            "mask": torch.from_numpy(mask[None, ...]).float(),
            "label": torch.tensor(sample["label"], dtype=torch.long),
            "path": str(sample["image_path"]),
            "defect_type": sample["defect_type"],
        }
