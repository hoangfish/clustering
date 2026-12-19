"""Training / evaluation loop for Contrastive Clustering.

`run_experiment(cfg)` trains one model, caches the result in `results/<cfg.name>.json`
(so re-running a notebook with "Run All" re-uses finished runs) and supports resuming from a
checkpoint if the session (e.g. Colab) is interrupted.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import KMeans

from .augment import GPUAugment, plain_view
from .data import ClusterDataset, load_dataset
from .metrics import evaluate_all, external_metrics
from .model import ContrastiveClustering, cc_loss
from .utils import Logger, get_device, set_seed


@dataclass
class Config:
    """Hyper-parameters of one experiment (defaults follow the paper where it states them)."""

    name: str = "cc"
    dataset: str = "cifar10"
    subset: int | None = None          # random subset size (fast runs / ablations)
    use_unlabeled: bool = False        # STL-10: also train on the 100k unlabeled images
    backbone: str = "resnet34"
    cifar_stem: bool = False           # 3x3 stem for small images (deviation from the paper)
    img_size: int = 224                # paper: every image is resized to 224x224
    use_blur: bool = False             # paper: GaussianBlur only for ImageNet-10/Dogs
    crop_scale_min: float = 0.08
    n_clusters: int | None = None      # None -> ground-truth number of classes
    feat_dim: int = 128                # dim of instance (row) space
    epochs: int = 1000
    batch_size: int = 256
    lr: float = 3e-4
    tau_ins: float = 0.5
    tau_clu: float = 1.0
    entropy_weight: float = 1.0
    ins_weight: float = 1.0
    clu_weight: float = 1.0
    loss_mode: str = "both"            # both | ins_only | clu_only
    aug_mode: str = "two_aug"          # two_aug | one_aug | none
    amp: bool = True
    seed: int = 0
    eval_every: int = 10
    snapshot_epochs: tuple = ()        # epochs at which ICH features are saved (t-SNE figure)
    ckpt_every: int = 5


def paper_config(**kw) -> Config:
    """Setting described in the paper: ResNet34, 224x224 inputs, 1000 epochs, batch 256."""
    return Config(**kw)


def light_config(**kw) -> Config:
    """Compute-friendly setting: ResNet18 with 3x3 stem, native 32x32 resolution (default 100 epochs;
    the notebooks pass epochs=30, which is what the submitted results use)."""
    base = dict(backbone="resnet18", cifar_stem=True, img_size=32, epochs=100)
    base.update(kw)
    return Config(**base)


def _cfg_dict(cfg: Config) -> dict:
    return json.loads(json.dumps(asdict(cfg)))  # tuples -> lists, for stable comparison


@torch.no_grad()
def extract(model, x_eval: torch.Tensor, cfg: Config, device, bs: int = 512):
    """Run the model on un-augmented images.

    Args:
        model: ContrastiveClustering.
        x_eval: uint8 tensor (N,3,H,W).
        cfg: config (img_size, amp).
        device: torch device.
        bs: inference batch size.

    Returns:
        (pred ids (N,), instance features z (N,d), backbone features h (N,D)) as numpy arrays.
    """
    model.eval()
    ps, zs, hs = [], [], []
    for i in range(0, len(x_eval), bs):
        xb = plain_view(x_eval[i:i + bs].to(device), cfg.img_size).contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, enabled=cfg.amp and device.type == "cuda"):
            p, z, h = model.predict(xb)
        ps.append(p.cpu()); zs.append(z.float().cpu()); hs.append(h.float().cpu())
    model.train()
    return torch.cat(ps).numpy(), torch.cat(zs).numpy(), torch.cat(hs).numpy()


def _snapshot(model, data: ClusterDataset, cfg: Config, device, n: int = 2000):
    """Features/predictions of a fixed random subset of n eval images (for t-SNE plots)."""
    idx = np.random.RandomState(0).choice(len(data.x_eval), min(n, len(data.x_eval)), replace=False)
    p, z, _ = extract(model, data.x_eval[idx], cfg, device)
    return {"idx": idx, "pred": p, "z": z.astype(np.float16), "y": data.y_eval[idx].numpy()}


def kmeans_baseline(data: ClusterDataset, seed: int = 0, n_init: int = 3) -> dict:
    """k-means on raw (flattened, [0,1]-scaled) pixels - the classical baseline.

    Args:
        data: dataset (uses x_eval / y_eval).
        seed: random_state of k-means.
        n_init: number of k-means restarts.

    Returns:
        dict with acc/nmi/ari (+ internal indices on the pixel space).
    """
    x = data.x_eval.flatten(1).float().div(255).numpy()
    pred = KMeans(data.n_clusters, n_init=n_init, random_state=seed).fit_predict(x)
    return evaluate_all(data.y_eval.numpy(), pred, x, seed)


def run_experiment(cfg: Config, results_dir="results", data_root="data", wandb_project=None,
                   group=None, force=False, verbose=True) -> dict:
    """Train + evaluate one configuration (cached and resumable).

    Args:
        cfg: experiment configuration.
        results_dir: where json/npz results and checkpoints are written.
        data_root: dataset directory.
        wandb_project: W&B project name; None disables tracking.
        group: W&B group name.
        force: ignore cached result / checkpoint.
        verbose: print progress.

    Returns:
        dict with keys cfg, metrics (ACC/NMI/ARI + internal), metrics_kmeans_z, history,
        train_time, cluster_sizes. Snapshots / predictions are stored in `<name>.npz`.
    """
    rdir = Path(results_dir); (rdir / "ckpt").mkdir(parents=True, exist_ok=True)
    f_json, f_npz, f_ckpt = rdir / f"{cfg.name}.json", rdir / f"{cfg.name}.npz", rdir / "ckpt" / f"{cfg.name}.pt"
    cdict = _cfg_dict(cfg)
    if f_json.exists() and not force:
        cached = json.loads(f_json.read_text())
        if cached["cfg"] == cdict:
            if verbose:
                print(f"[cache] {cfg.name}: loaded finished run")
            return cached
        print(f"[cache] {cfg.name}: config changed -> re-running")

    set_seed(cfg.seed)
    device = get_device()
    data = load_dataset(cfg.dataset, data_root, cfg.use_unlabeled, cfg.subset, cfg.seed)
    m = cfg.n_clusters or data.n_clusters
    model = ContrastiveClustering(m, cfg.backbone, cfg.feat_dim, cfg.cifar_stem).to(device)
    model = model.to(memory_format=torch.channels_last)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)  # no weight decay / scheduler (paper)
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    aug = GPUAugment(cfg.img_size, (cfg.crop_scale_min, 1.0), use_blur=cfg.use_blur)
    x_train = data.x_train
    if device.type == "cuda" and x_train.numel() < 3e9:
        x_train = x_train.to(device)

    hist, snaps, start = [], {}, 1
    if f_ckpt.exists() and not force:
        ck = torch.load(f_ckpt, map_location=device, weights_only=False)
        if ck["cfg"] == cdict:
            model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
            scaler.load_state_dict(ck["scaler"]); hist, snaps, start = ck["hist"], ck["snaps"], ck["epoch"] + 1
            print(f"[resume] {cfg.name} from epoch {ck['epoch']}")
    snap_ep = set(cfg.snapshot_epochs) | ({cfg.epochs} if cfg.snapshot_epochs else set())
    if 0 in snap_ep and start == 1:
        snaps[0] = _snapshot(model, data, cfg, device)

    def view(xb, which):
        if cfg.aug_mode == "two_aug" or (cfg.aug_mode == "one_aug" and which == "a"):
            return aug(xb)
        return plain_view(xb, cfg.img_size)

    log = Logger(wandb_project, cfg.name, cdict, group)
    n, bs, t0 = len(x_train), cfg.batch_size, time.time()
    model.train()
    for ep in range(start, cfg.epochs + 1):
        perm, acc, steps = torch.randperm(n), {}, 0
        for i in range(0, n - bs + 1, bs):  # drop_last: constant N (needed for column statistics)
            xb = x_train[perm[i:i + bs].to(x_train.device)].to(device, non_blocking=True)
            va, vb = view(xb, "a"), view(xb, "b")
            inp = torch.cat([va, vb]).contiguous(memory_format=torch.channels_last)
            with torch.autocast(device.type, enabled=use_amp):
                z, y = model(inp)
            (za, zb), (ya, yb) = z.chunk(2), y.chunk(2)
            loss, st = cc_loss(za, zb, ya, yb, cfg.tau_ins, cfg.tau_clu, cfg.loss_mode,
                               cfg.ins_weight, cfg.clu_weight, cfg.entropy_weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            for k, v in st.items():
                acc[k] = acc.get(k, 0.0) + v
            steps += 1
        row = {"epoch": ep, **{k: v / max(steps, 1) for k, v in acc.items()}, "time": time.time() - t0}
        if ep % cfg.eval_every == 0 or ep == cfg.epochs:
            pred, _, _ = extract(model, data.x_eval, cfg, device)
            row.update({f"eval_{k}": v for k, v in external_metrics(data.y_eval.numpy(), pred).items()})
            if verbose:
                print(f"[{cfg.name}] ep {ep}/{cfg.epochs} loss {row['loss']:.3f} "
                      f"acc {row['eval_acc']:.3f} nmi {row['eval_nmi']:.3f} ({row['time']:.0f}s)")
        hist.append(row); log.log(row, step=ep)
        if ep in snap_ep:
            snaps[ep] = _snapshot(model, data, cfg, device)
        if ep % cfg.ckpt_every == 0 and ep < cfg.epochs:
            torch.save({"cfg": cdict, "model": model.state_dict(), "opt": opt.state_dict(),
                        "scaler": scaler.state_dict(), "hist": hist, "snaps": snaps, "epoch": ep}, f_ckpt)

    # ---- final evaluation -------------------------------------------------------------------
    pred, z, _ = extract(model, data.x_eval, cfg, device)
    y = data.y_eval.numpy()
    zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    pred_km = KMeans(m, n_init=5, random_state=cfg.seed).fit_predict(zn)  # k-means in row space
    met_head = evaluate_all(y, pred, zn, cfg.seed)
    met_km = evaluate_all(y, pred_km, zn, cfg.seed)
    metrics = met_km if cfg.loss_mode == "ins_only" else met_head  # ICH-only has no usable CCH
    res = {"cfg": cdict, "metrics": metrics, "metrics_cch": met_head, "metrics_kmeans_z": met_km,
           "history": hist, "train_time": time.time() - t0,
           "cluster_sizes": np.bincount(pred, minlength=m).tolist()}
    arrays = {"pred": pred.astype(np.int16), "pred_kmeans": pred_km.astype(np.int16), "y": y}
    for ep, s in snaps.items():
        for k, v in s.items():
            arrays[f"snap{ep}_{k}"] = v
    np.savez_compressed(f_npz, **arrays)
    f_json.write_text(json.dumps(res))
    log.summary({f"final_{k}": v for k, v in metrics.items()}); log.finish()
    if f_ckpt.exists():
        f_ckpt.unlink()
    return res


def load_arrays(name: str, results_dir="results") -> dict:
    """Load the npz with predictions and t-SNE snapshots written by `run_experiment`."""
    return dict(np.load(Path(results_dir) / f"{name}.npz"))
