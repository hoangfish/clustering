"""Helpers: reproducibility, optional Weights & Biases logging and the numbers reported in the paper."""
from __future__ import annotations

import os
import random

import numpy as np
import torch

from .metrics import relative_deviation


def set_seed(seed: int) -> None:
    """Seed python, numpy and torch (CPU+CUDA) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """cuda > mps > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Logger:
    """Thin wrapper over wandb; silently becomes a no-op if wandb is missing / disabled.

    Args:
        project: W&B project name (None -> disabled).
        name: run name.
        config: dict of hyper-parameters stored with the run.
        group: optional W&B group (e.g. the notebook name).
    """

    def __init__(self, project: str | None, name: str, config: dict, group: str | None = None):
        self.run = None
        if project and os.environ.get("WANDB_MODE") != "disabled":
            try:
                import wandb

                self.run = wandb.init(project=project, name=name, config=config, group=group,
                                      reinit=True)
            except Exception as e:  # no login / no wandb installed
                print(f"[wandb disabled] {e}")

    def log(self, data: dict, step: int | None = None) -> None:
        """Log a dict of scalars."""
        if self.run is not None:
            self.run.log(data, step=step)

    def summary(self, data: dict) -> None:
        """Write final values to the run summary."""
        if self.run is not None:
            for k, v in data.items():
                self.run.summary[k] = v

    def finish(self) -> None:
        """Close the run."""
        if self.run is not None:
            self.run.finish()


# --- numbers reported in the paper (Table 2-5), (NMI, ACC, ARI) -------------------------------
PAPER_TABLE2 = {
    "cifar10": {"K-means": (0.087, 0.229, 0.049), "DEC": (0.257, 0.301, 0.161),
                "DAC": (0.396, 0.522, 0.306), "DCCM": (0.496, 0.623, 0.408),
                "PICA": (0.591, 0.696, 0.512), "CC": (0.705, 0.790, 0.637)},
    "cifar100": {"K-means": (0.084, 0.130, 0.028), "DEC": (0.136, 0.185, 0.050),
                 "DAC": (0.185, 0.238, 0.088), "DCCM": (0.285, 0.327, 0.173),
                 "PICA": (0.310, 0.337, 0.171), "CC": (0.431, 0.429, 0.266)},
    "stl10": {"K-means": (0.125, 0.192, 0.061), "DEC": (0.276, 0.359, 0.186),
              "DAC": (0.366, 0.470, 0.257), "DCCM": (0.376, 0.482, 0.262),
              "PICA": (0.611, 0.713, 0.531), "CC": (0.764, 0.850, 0.726)},
}
PAPER_AUG = {"two_aug": (0.705, 0.790, 0.637), "one_aug": (0.630, 0.690, 0.533),
             "none": (0.045, 0.169, 0.022)}  # Table 3, CIFAR-10
PAPER_HEADS = {"both": (0.705, 0.790, 0.637), "ins_only": (0.699, 0.782, 0.616),
               "clu_only": (0.592, 0.657, 0.499)}  # Table 4, CIFAR-10
PAPER_BACKBONE = {"resnet18": (0.650, 0.736, 0.569), "resnet34": (0.705, 0.790, 0.637),
                  "resnet50": (0.663, 0.747, 0.585)}  # Table 5, CIFAR-10


def compare_with_paper(ours: dict, paper: tuple) -> dict:
    """Build a row {metric: ours, metric_paper, metric_dev%} for NMI/ACC/ARI.

    Args:
        ours: dict with keys nmi, acc, ari.
        paper: (nmi, acc, ari) reported in the paper.
    """
    row = {}
    for k, p in zip(("nmi", "acc", "ari"), paper):
        row[f"{k.upper()} ours"] = round(ours[k], 3)
        row[f"{k.upper()} paper"] = p
        row[f"{k.upper()} dev %"] = round(relative_deviation(ours[k], p), 1)
    return row


def env_int(name: str, default: int) -> int:
    """Read an integer from the environment (used for quick overrides in notebooks)."""
    return int(os.environ.get(name, default))
