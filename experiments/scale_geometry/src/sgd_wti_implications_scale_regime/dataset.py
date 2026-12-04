from __future__ import annotations

import gzip
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

TensorTuple = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def _subset_split(x: np.ndarray, y: np.ndarray, test_size: int, train_subset: int, val_subset: int, seed: int):
    xtr, xva, ytr, yva = train_test_split(x, y, test_size=test_size, random_state=seed, stratify=y)
    if train_subset and train_subset < len(xtr):
        xtr, _, ytr, _ = train_test_split(xtr, ytr, train_size=train_subset, random_state=seed + 1, stratify=ytr)
    if val_subset and val_subset < len(xva):
        xva, _, yva, _ = train_test_split(xva, yva, train_size=val_subset, random_state=seed + 2, stratify=yva)
    return xtr, ytr, xva, yva


def load_dataset_cached(root: Path, dataset_name: str, train_subset: int, val_subset: int, seed: int) -> TensorTuple:
    if dataset_name == "fashion_mnist_openml":
        images, labels = [], []
        for split in ("train", "t10k"):
            with gzip.open(root / f"{split}-images-idx3-ubyte.gz", "rb") as f:
                images.append(np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 784))
            with gzip.open(root / f"{split}-labels-idx1-ubyte.gz", "rb") as f:
                labels.append(np.frombuffer(f.read(), dtype=np.uint8, offset=8))
        x = np.concatenate(images).astype(np.float32) / 255.0
        y = np.concatenate(labels).astype(np.int64)
        x = (x - 0.2860) / 0.3530
        xtr, ytr, xva, yva = _subset_split(x, y, 10000, train_subset, val_subset, seed)
    elif dataset_name == "digits_local":
        bunch = load_digits()
        x = bunch.data.astype(np.float32) / 16.0
        y = bunch.target.astype(np.int64)
        x = (x - x.mean(axis=0, keepdims=True)) / (x.std(axis=0, keepdims=True) + 1.0e-6)
        xtr, ytr, xva, yva = _subset_split(x, y, max(200, len(x) // 5), train_subset, val_subset, seed)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return torch.from_numpy(xtr), torch.from_numpy(ytr), torch.from_numpy(xva), torch.from_numpy(yva)
