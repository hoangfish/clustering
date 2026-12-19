"""Clustering evaluation metrics.

External metrics (need ground truth): ACC (Hungarian matching), NMI, ARI.
Internal metrics (no labels): Silhouette, Davies-Bouldin, Calinski-Harabasz.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def hungarian_match(y_true: np.ndarray, y_pred: np.ndarray) -> dict[int, int]:
    """Find the best one-to-one mapping from predicted cluster ids to true class ids.

    Args:
        y_true: (n,) ground-truth labels.
        y_pred: (n,) predicted cluster ids (may have a different number of ids).

    Returns:
        Dict mapping predicted id -> true id (Hungarian algorithm on the contingency matrix).
    """
    y_true = np.asarray(y_true).astype(np.int64)
    y_pred = np.asarray(y_pred).astype(np.int64)
    d = int(max(y_true.max(), y_pred.max())) + 1
    w = np.zeros((d, d), dtype=np.int64)
    np.add.at(w, (y_pred, y_true), 1)
    rows, cols = linear_sum_assignment(-w)
    return {int(r): int(c) for r, c in zip(rows, cols)}


def clustering_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Unsupervised clustering accuracy (ACC) with optimal Hungarian matching.

    Args:
        y_true: (n,) ground-truth labels.
        y_pred: (n,) predicted cluster ids.

    Returns:
        Fraction of samples correctly assigned under the best cluster->class mapping.
    """
    mapping = hungarian_match(y_true, y_pred)
    mapped = np.array([mapping[int(p)] for p in y_pred])
    return float((mapped == np.asarray(y_true)).mean())


def external_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute ACC, NMI and ARI.

    Args:
        y_true: ground-truth labels, shape (n,).
        y_pred: predicted cluster ids, shape (n,).

    Returns:
        {"acc", "nmi", "ari"} as python floats.
    """
    return {
        "acc": clustering_accuracy(y_true, y_pred),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
    }


def internal_metrics(
    feats: np.ndarray, y_pred: np.ndarray, sample_size: int = 10000, seed: int = 0
) -> dict[str, float]:
    """Compute label-free indices (Silhouette, Davies-Bouldin, Calinski-Harabasz).

    Args:
        feats: (n, d) feature matrix in which the clusters are judged.
        y_pred: (n,) predicted cluster ids.
        sample_size: random subsample size (silhouette is O(n^2)).
        seed: seed for the subsample.

    Returns:
        {"silhouette", "davies_bouldin", "calinski_harabasz"}; NaN if fewer than 2 clusters.
    """
    nan = {"silhouette": float("nan"), "davies_bouldin": float("nan"), "calinski_harabasz": float("nan")}
    feats = np.asarray(feats, dtype=np.float64)
    y_pred = np.asarray(y_pred)
    if len(feats) > sample_size:
        idx = np.random.RandomState(seed).choice(len(feats), sample_size, replace=False)
        feats, y_pred = feats[idx], y_pred[idx]
    if len(np.unique(y_pred)) < 2:
        return nan
    return {
        "silhouette": float(silhouette_score(feats, y_pred)),
        "davies_bouldin": float(davies_bouldin_score(feats, y_pred)),
        "calinski_harabasz": float(calinski_harabasz_score(feats, y_pred)),
    }


def evaluate_all(y_true, y_pred, feats=None, seed: int = 0) -> dict[str, float]:
    """External metrics plus (optionally) internal metrics computed on `feats`."""
    out = external_metrics(y_true, y_pred)
    if feats is not None:
        out.update(internal_metrics(feats, y_pred, seed=seed))
    return out


def relative_deviation(ours: float, paper: float) -> float:
    """Relative deviation in percent: (ours - paper) / paper * 100."""
    return float((ours - paper) / paper * 100.0)
