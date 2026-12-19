"""Contrastive Clustering (Li et al.) - implementation written from the paper description.

Components
----------
* PCB  (pair construction backbone): shared ResNet f(.)            -> h
* ICH  (instance-level head)       : 2-layer MLP g_I(.), dim 128    -> z   (row space)
* CCH  (cluster-level head)        : 2-layer MLP g_C(.) + softmax   -> y   (column space)

Losses
------
* L_ins: NT-Xent over the 2N instance embeddings (Eq. 1-3)
* L_clu: NT-Xent over the 2M cluster representations (columns of Y) (Eq. 4-6)
         + entropy regulariser that prevents the trivial "everything in one cluster" solution.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


def build_backbone(name: str = "resnet34", cifar_stem: bool = False) -> tuple[nn.Module, int]:
    """Create a randomly initialised ResNet feature extractor.

    Args:
        name: resnet18 / resnet34 / resnet50.
        cifar_stem: if True replace the 7x7/stride-2 conv + max-pool by a 3x3/stride-1 conv
            (a common adaptation for 32x32 inputs; NOT used in the paper's main setting).

    Returns:
        (module mapping (B,3,H,W) -> (B,d), feature dimension d).
    """
    net = getattr(torchvision.models, name)(weights=None)
    dim = net.fc.in_features
    net.fc = nn.Identity()
    if cifar_stem:
        net.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        net.maxpool = nn.Identity()
    return net, dim


class ContrastiveClustering(nn.Module):
    """Backbone + instance head + cluster head.

    Args:
        n_clusters: M, number of clusters (= output dim of the cluster head).
        backbone: resnet18/34/50.
        feat_dim: dimension of the instance (row) space, 128 in the paper.
        cifar_stem: see `build_backbone`.
    """

    def __init__(self, n_clusters: int, backbone: str = "resnet34", feat_dim: int = 128,
                 cifar_stem: bool = False):
        super().__init__()
        self.backbone, d = build_backbone(backbone, cifar_stem)
        self.ins_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, feat_dim))
        self.clu_head = nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=True), nn.Linear(d, n_clusters))
        self.n_clusters = n_clusters

    def forward(self, x: torch.Tensor):
        """Return (z, y): instance embeddings (B, feat_dim) and soft labels (B, M)."""
        h = self.backbone(x)
        return self.ins_head(h), F.softmax(self.clu_head(h), dim=1)

    @torch.no_grad()
    def predict(self, x: torch.Tensor):
        """Return (cluster ids, z, h) for an (augmentation-free) batch."""
        h = self.backbone(x)
        z = self.ins_head(h)
        y = F.softmax(self.clu_head(h), dim=1)
        return y.argmax(1), z, h


def nt_xent(u: torch.Tensor, v: torch.Tensor, tau: float):
    """Normalised temperature-scaled cross entropy between two aligned views.

    For each of the 2n vectors the positive is its counterpart in the other view and the
    2n-2 remaining vectors are negatives (the self-pair is excluded), cf. Eq. 2 / Eq. 5.

    Args:
        u, v: (n, d) tensors, row i of `u` and row i of `v` form a positive pair.
        tau: temperature.

    Returns:
        (loss averaged over the 2n anchors, dict with mean positive / negative cosine similarity)
    """
    n = u.shape[0]
    z = F.normalize(torch.cat([u, v], 0), dim=1)
    sim = z @ z.t()
    logits = (sim / tau).masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    loss = F.cross_entropy(logits, target)
    with torch.no_grad():
        pos = sim[torch.arange(2 * n), target].mean()
        neg = (sim.sum() - sim.diagonal().sum() - pos * 2 * n) / (2 * n * (2 * n - 2))
    return loss, {"pos": pos.item(), "neg": neg.item()}


def cluster_entropy_reg(y_a: torch.Tensor, y_b: torch.Tensor) -> torch.Tensor:
    """Entropy regulariser on the batch-level cluster distribution.

    P(c_k) = sum_n Y[n,k] / ||Y||_1 is the fraction of the batch assigned to cluster k. We return
    sum over both views of (log M - H(P)) >= 0, which is 0 for a uniform distribution and grows
    when samples collapse to few clusters. NOTE: the paper writes "- H(Y)" with H defined as
    sum p log p (a *negative* entropy); taken literally this would minimise entropy, so we use
    the sign that matches the stated purpose (maximise the entropy of the assignment).
    """
    m = y_a.shape[1]
    reg = 0.0
    for y in (y_a, y_b):
        p = y.sum(0)
        p = p / p.sum()
        reg = reg + math.log(m) + (p * torch.log(p + 1e-8)).sum()
    return reg


def cc_loss(z_a, z_b, y_a, y_b, tau_ins=0.5, tau_clu=1.0, mode="both",
            ins_weight=1.0, clu_weight=1.0, entropy_weight=1.0):
    """Overall Contrastive-Clustering objective  L = L_ins + L_clu  (Eq. 7).

    Args:
        z_a, z_b: (N, d) instance embeddings of the two views.
        y_a, y_b: (N, M) soft cluster assignments (rows sum to 1).
        tau_ins, tau_clu: temperatures tau_I and tau_C.
        mode: "both" | "ins_only" | "clu_only" (used by the head ablation).
        ins_weight, clu_weight: weights of the two losses (1/1 in the paper).
        entropy_weight: weight of the entropy regulariser inside L_clu.

    Returns:
        (total loss, dict of scalar statistics for logging).
    """
    z_a, z_b, y_a, y_b = z_a.float(), z_b.float(), y_a.float(), y_b.float()
    zero = z_a.new_zeros(())
    stats = {}
    l_ins = l_clu = ent = zero
    if mode in ("both", "ins_only"):
        l_ins, s = nt_xent(z_a, z_b, tau_ins)
        stats.update(ins_pos=s["pos"], ins_neg=s["neg"])
    if mode in ("both", "clu_only"):
        l_c, s = nt_xent(y_a.t(), y_b.t(), tau_clu)  # columns of Y = cluster representations
        ent = cluster_entropy_reg(y_a, y_b)
        l_clu = l_c + entropy_weight * ent
        stats.update(clu_pos=s["pos"], clu_neg=s["neg"])
    total = ins_weight * l_ins + clu_weight * l_clu
    stats.update(loss=total.detach().item(), l_ins=l_ins.detach().item(), l_clu=l_clu.detach().item(),
                 ent=float(ent.detach()) if torch.is_tensor(ent) else float(ent))
    return total, stats
