"""Paired Document Shadow Removal Dataset for SD7K, Kligler, and Jung.

Phase 2.1 update: adds optional `allowed_stems` filtering so training and internal
validation can be strictly partitioned by pHash document clusters without ever
reading SD7K/test during training.
"""
from pathlib import Path
import random
from typing import Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
INPUT_CANDIDATES = ["input", "shadow", "shadowed", "images", "src", "a"]
TARGET_CANDIDATES = ["target", "gt", "shadow_free", "clean", "free", "b"]


def find_pair_dirs(base_dir: Path) -> Tuple[Path, Path]:
    if not base_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {base_dir}")
    subdirs = {d.name.lower(): d for d in base_dir.iterdir() if d.is_dir()}
    in_dir = next((subdirs[k] for k in INPUT_CANDIDATES if k in subdirs), None)
    gt_dir = next((subdirs[k] for k in TARGET_CANDIDATES if k in subdirs), None)
    if in_dir is None or gt_dir is None:
        raise FileNotFoundError(
            f"Could not locate paired input/target folders inside {base_dir}. "
            f"Found subfolders: {list(subdirs.keys())}"
        )
    return in_dir, gt_dir


def collect_pairs(base_dir: Path) -> List[Tuple[str, Path, Path]]:
    in_dir, gt_dir = find_pair_dirs(base_dir)
    in_map = {p.stem: p for p in sorted(in_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    gt_map = {p.stem: p for p in sorted(gt_dir.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTS}
    common = sorted(set(in_map.keys()) & set(gt_map.keys()))
    if not common:
        raise RuntimeError(f"No matched image pairs found in {base_dir}")
    return [(stem, in_map[stem], gt_map[stem]) for stem in common]


def _resize_long_side(img: Image.Image, max_side: int) -> Image.Image:
    w, h = img.size
    long_side = max(w, h)
    if long_side <= max_side:
        return img
    scale = max_side / float(long_side)
    new_w = max(16, int(round(w * scale / 16.0)) * 16)
    new_h = max(16, int(round(h * scale / 16.0)) * 16)
    return img.resize((new_w, new_h), Image.BICUBIC)


def _pad_to_multiple(img: torch.Tensor, mult: int = 16) -> Tuple[torch.Tensor, Tuple[int, int]]:
    _, h, w = img.shape
    pad_h = (mult - h % mult) % mult
    pad_w = (mult - w % mult) % mult
    if pad_h > 0 or pad_w > 0:
        img = torch.nn.functional.pad(img.unsqueeze(0), (0, pad_w, 0, pad_h), mode="reflect").squeeze(0)
    return img, (h, w)


class PairedShadowDataset(Dataset):
    """Synchronized paired shadow / shadow-free document dataset."""

    def __init__(
        self,
        split_dir: str,
        is_train: bool = True,
        crop_size: Optional[int] = 512,
        resize_long_side: Optional[int] = 1024,
        augment: bool = True,
        max_samples: Optional[int] = None,
        seed: int = 42,
        allowed_stems: Optional[Iterable[str]] = None,
    ):
        self.split_dir = Path(split_dir)
        self.is_train = is_train
        self.crop_size = crop_size
        self.resize_long_side = resize_long_side
        self.augment = augment and is_train

        pairs = collect_pairs(self.split_dir)
        if allowed_stems is not None:
            stem_set = set(allowed_stems)
            pairs = [p for p in pairs if p[0] in stem_set]
            if not pairs:
                raise RuntimeError(
                    f"No matched pairs remained in {self.split_dir} after allowed_stems filtering."
                )
        if max_samples is not None and max_samples < len(pairs):
            rng = random.Random(seed)
            pairs = rng.sample(pairs, max_samples)
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def _pil_to_tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    def __getitem__(self, idx: int):
        stem, in_path, gt_path = self.pairs[idx]
        with Image.open(in_path) as im_in, Image.open(gt_path) as im_gt:
            im_in = im_in.convert("RGB")
            im_gt = im_gt.convert("RGB")

            if self.resize_long_side is not None:
                im_in = _resize_long_side(im_in, self.resize_long_side)
                im_gt = _resize_long_side(im_gt, self.resize_long_side)

            if self.is_train and self.crop_size is not None:
                w, h = im_in.size
                cs = self.crop_size
                if w < cs or h < cs:
                    scale = max(cs / float(w), cs / float(h))
                    new_w = max(cs, int(round(w * scale)))
                    new_h = max(cs, int(round(h * scale)))
                    im_in = im_in.resize((new_w, new_h), Image.BICUBIC)
                    im_gt = im_gt.resize((new_w, new_h), Image.BICUBIC)
                    w, h = new_w, new_h
                x0 = random.randint(0, w - cs)
                y0 = random.randint(0, h - cs)
                im_in = im_in.crop((x0, y0, x0 + cs, y0 + cs))
                im_gt = im_gt.crop((x0, y0, x0 + cs, y0 + cs))

            x = self._pil_to_tensor(im_in)
            y = self._pil_to_tensor(im_gt)

            if self.augment:
                if random.random() < 0.5:
                    x = torch.flip(x, dims=[2])
                    y = torch.flip(y, dims=[2])
                if random.random() < 0.5:
                    x = torch.flip(x, dims=[1])
                    y = torch.flip(y, dims=[1])
                k = random.randint(0, 3)
                if k > 0:
                    x = torch.rot90(x, k, dims=[1, 2])
                    y = torch.rot90(y, k, dims=[1, 2])

            if not self.is_train:
                x, orig_hw = _pad_to_multiple(x, mult=16)
                return {"input": x, "target": y, "stem": stem, "orig_h": orig_hw[0], "orig_w": orig_hw[1]}

            return {"input": x, "target": y, "stem": stem}
