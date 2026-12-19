"""Dataset loading. Every dataset is returned as an in-memory uint8 tensor (N, C, H, W)
so that augmentation can run on the GPU (see augment.py).

Supported: cifar10, cifar100 (20 super-classes), stl10, fmnist, svhn, synthetic.
Datasets are downloaded by torchvision into `root` on first use.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class ClusterDataset:
    """Container for a clustering dataset.

    Attributes:
        name: dataset name.
        x_train: uint8 tensor (N_train, 3, H, W) used for training (may include unlabeled data).
        x_eval: uint8 tensor (N_eval, 3, H, W) used for evaluation.
        y_eval: int64 tensor (N_eval,) ground-truth labels of x_eval.
        n_clusters: number of ground-truth classes.
    """

    name: str
    x_train: torch.Tensor
    x_eval: torch.Tensor
    y_eval: torch.Tensor
    n_clusters: int


def _to_nchw(arr: np.ndarray) -> torch.Tensor:
    """Convert numpy images (N,H,W), (N,H,W,C) or (N,C,H,W) to uint8 tensor (N,3,H,W)."""
    t = torch.from_numpy(np.ascontiguousarray(arr))
    if t.ndim == 3:  # grayscale -> 3 channels
        t = t.unsqueeze(1).repeat(1, 3, 1, 1)
    elif t.shape[-1] in (1, 3):  # NHWC
        t = t.permute(0, 3, 1, 2)
        if t.shape[1] == 1:
            t = t.repeat(1, 3, 1, 1)
    return t.contiguous().to(torch.uint8)


def _synthetic(n_per_class: int = 200, n_classes: int = 10, size: int = 32, seed: int = 0):
    """Tiny synthetic dataset (coloured blobs) used only for smoke tests."""
    g = np.random.RandomState(seed)
    xs, ys = [], []
    yy, xx = np.mgrid[0:size, 0:size]
    for c in range(n_classes):
        color = g.rand(3)
        cx, cy = g.rand(2) * size
        for _ in range(n_per_class):
            jx, jy = cx + g.randn() * 2, cy + g.randn() * 2
            blob = np.exp(-(((xx - jx) ** 2 + (yy - jy) ** 2) / (2 * (3 + c % 3) ** 2)))
            img = blob[..., None] * color[None, None, :] + 0.1 * g.rand(size, size, 3)
            xs.append(np.clip(img * 255, 0, 255).astype(np.uint8))
            ys.append(c)
    return np.stack(xs), np.array(ys)


def load_dataset(
    name: str,
    root: str | Path = "data",
    use_unlabeled: bool = False,
    subset: int | None = None,
    seed: int = 0,
) -> ClusterDataset:
    """Load a clustering dataset.

    Args:
        name: one of cifar10, cifar100, stl10, fmnist, svhn, synthetic.
        root: directory where torchvision stores/downloads the data.
        use_unlabeled: (stl10 only) also use the 100k unlabeled images for *training*.
        subset: if given, keep a random subset of this size (fixed by `seed`) - for fast runs.
        seed: seed of the subset selection.

    Returns:
        ClusterDataset. As in the paper, train+test splits are merged for evaluation.
    """
    import torchvision.datasets as D

    root = str(root)
    name = name.lower()
    if name == "cifar10":
        tr, te = D.CIFAR10(root, True, download=True), D.CIFAR10(root, False, download=True)
        x = np.concatenate([tr.data, te.data])
        y = np.concatenate([tr.targets, te.targets])
        k = 10
    elif name == "cifar100":
        tr, te = D.CIFAR100(root, True, download=True), D.CIFAR100(root, False, download=True)
        x = np.concatenate([tr.data, te.data])
        base = Path(root) / "cifar-100-python"
        coarse = []
        for split in ("train", "test"):  # torchvision drops the coarse labels -> read pickle
            with open(base / split, "rb") as f:
                coarse += pickle.load(f, encoding="latin1")["coarse_labels"]
        y = np.array(coarse)
        k = 20
    elif name == "stl10":
        tr, te = D.STL10(root, "train", download=True), D.STL10(root, "test", download=True)
        x = np.concatenate([tr.data, te.data])  # already (N,3,96,96)
        y = np.concatenate([tr.labels, te.labels])
        k = 10
    elif name == "fmnist":
        tr, te = D.FashionMNIST(root, True, download=True), D.FashionMNIST(root, False, download=True)
        x = np.concatenate([tr.data.numpy(), te.data.numpy()])
        y = np.concatenate([tr.targets.numpy(), te.targets.numpy()])
        k = 10
    elif name == "svhn":
        tr, te = D.SVHN(root, "train", download=True), D.SVHN(root, "test", download=True)
        x = np.concatenate([tr.data, te.data])  # (N,3,32,32)
        y = np.concatenate([tr.labels, te.labels])
        k = 10
    elif name == "synthetic":
        x, y = _synthetic(seed=seed)
        k = 10
    else:
        raise ValueError(f"unknown dataset {name}")

    if subset is not None and subset < len(x):
        idx = np.random.RandomState(seed).choice(len(x), subset, replace=False)
        x, y = x[idx], y[idx]

    x_eval = _to_nchw(x)
    x_train = x_eval
    if name == "stl10" and use_unlabeled:
        un = D.STL10(root, "unlabeled", download=True)
        x_train = torch.cat([x_eval, _to_nchw(un.data)])
    return ClusterDataset(name, x_train, x_eval, torch.from_numpy(y).long(), k)
