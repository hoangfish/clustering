import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import os
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    ROOT = Path(mo.notebook_dir()).parent
    sys.path.insert(0, str(ROOT))
    from src.data import load_dataset
    from src.augment import GPUAugment
    from src.metrics import relative_deviation
    from src.trainer import (Config, kmeans_baseline, light_config, load_arrays,
                             paper_config, run_experiment)
    from src.utils import PAPER_TABLE2, compare_with_paper, get_device, set_seed
    return (GPUAugment, PAPER_TABLE2, ROOT, compare_with_paper, get_device, kmeans_baseline,
            light_config, load_arrays, load_dataset, mo, np, os, paper_config, pd, plt,
            run_experiment, set_seed)


@app.cell
def _(mo):
    mo.md(r"""
    # Notebook 01 - Tái hiện thực nghiệm chính của *Contrastive Clustering* (CC)

    Notebook này làm 3 việc:

    1. **Bảng so sánh chính (Table 2 của paper)** trên CIFAR-10 và CIFAR-100 (20 super-class):
       cài đặt lại CC từ đầu (`src/model.py`), chạy, rồi so sánh số của nhóm với số trong paper
       (kèm độ lệch tương đối).
    2. **Hình độ tương đồng cặp (Fig. 3)**: similarity của cặp positive/negative ở mức instance và cluster
       theo epoch.
    3. **Hình tiến hoá feature (Fig. 4)**: t-SNE của không gian hàng (ICH) tại nhiều thời điểm huấn luyện.

    > Mọi hàm quan trọng nằm trong `src/` và có docstring. Kết quả được cache trong `results/`
    > nên *Run All* lần sau chỉ đọc lại kết quả đã chạy xong.
    """)
    return


@app.cell
def _(get_device, light_config, os, paper_config, set_seed):
    # ------------------------- CẤU HÌNH (chỉnh ở đây) -------------------------
    QUICK = os.environ.get("CC_QUICK") == "1"        # chạy thử cực nhanh trên dữ liệu synthetic
    PRESET = os.environ.get("CC_PRESET", "light")     # "light" (tiết kiệm GPU) | "paper" (224x224, ResNet34)
    EPOCHS = int(os.environ.get("CC_EPOCHS", 100))     # kết quả nộp: 100 epoch (paper: 1000)
    DATASETS = ["synthetic"] if QUICK else os.environ.get("CC_DATASETS", "cifar10,cifar100").split(",")
    SEED = 0
    WANDB_PROJECT = os.environ.get("WANDB_PROJECT", "contrastive-clustering")  # None để tắt
    if QUICK:
        EPOCHS, WANDB_PROJECT = 2, None
    RESULTS, DATA = "results", "data"
    SNAP = sorted({0, max(1, EPOCHS // 5), EPOCHS // 2, EPOCHS})  # epoch lưu feature cho t-SNE
    set_seed(SEED)

    def make_cfg(dataset, **kw):
        """Tạo Config cho một dataset theo PRESET; `kw` ghi đè tham số."""
        base = dict(name=f"main_{dataset}", dataset=dataset, epochs=EPOCHS, seed=SEED,
                    eval_every=max(1, EPOCHS // 10), snapshot_epochs=tuple(SNAP))
        if QUICK:
            base.update(subset=256, batch_size=64, amp=False, eval_every=1)
        base.update(kw)
        return (light_config if PRESET == "light" else paper_config)(**base)

    print("device:", get_device(), "| preset:", PRESET, "| epochs:", EPOCHS, "| datasets:", DATASETS)
    return DATA, DATASETS, EPOCHS, QUICK, RESULTS, SEED, SNAP, WANDB_PROJECT, make_cfg


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Dữ liệu và các phép augmentation

    CC tạo cặp positive bằng hai phép biến đổi ngẫu nhiên $T^a, T^b$ (ResizedCrop, HorizontalFlip,
    ColorJitter, Grayscale, GaussianBlur). Nhóm cài đặt các phép này **trên GPU theo batch**
    (`src/augment.py`) để tránh nghẽn CPU. Hình dưới: ảnh gốc và hai view ngẫu nhiên.
    """)
    return


@app.cell
def _(DATA, DATASETS, GPUAugment, load_dataset, np, plt):
    _ds = load_dataset(DATASETS[0], DATA, subset=2000 if DATASETS[0] == "synthetic" else None)
    _x = _ds.x_eval[:6]
    _aug = GPUAugment(64)
    _a, _b = _aug(_x), _aug(_x)

    def _show(t):
        t = t * np.array([0.229, 0.224, 0.225])[:, None, None] + np.array([0.485, 0.456, 0.406])[:, None, None]
        return np.clip(t.transpose(1, 2, 0), 0, 1)

    fig_aug, _axs = plt.subplots(3, 6, figsize=(9, 4.8))
    for _i in range(6):
        _axs[0, _i].imshow(_x[_i].permute(1, 2, 0).numpy())
        _axs[1, _i].imshow(_show(_a[_i].numpy()))
        _axs[2, _i].imshow(_show(_b[_i].numpy()))
    for _r, _t in enumerate(["original", "view a", "view b"]):
        _axs[_r, 0].set_ylabel(_t)
    for _ax in _axs.ravel():
        _ax.set_xticks([]); _ax.set_yticks([])
    fig_aug.suptitle(f"{DATASETS[0]}: ảnh gốc và hai view augment")
    fig_aug.tight_layout()
    fig_aug
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. Baseline cổ điển: k-means trên pixel thô

    Baseline do nhóm tự chạy (scikit-learn `KMeans`) để đối chiếu với dòng K-means trong Table 2 của paper.
    """)
    return


@app.cell
def _(DATA, DATASETS, SEED, kmeans_baseline, load_dataset, pd):
    km_results = {}
    for _name in DATASETS:
        _d = load_dataset(_name, DATA, subset=2000 if _name == "synthetic" else None)
        km_results[_name] = kmeans_baseline(_d, seed=SEED)
    pd.DataFrame(km_results).T.round(3)
    return (km_results,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Huấn luyện CC

    Mục tiêu: $\mathcal{L}=\mathcal{L}_{ins}+\mathcal{L}_{clu}$ (Eq. 7), tối ưu bằng Adam (lr $3\times10^{-4}$,
    không weight decay/scheduler), batch 256, $\tau_I=0.5$, $\tau_C=1.0$, chiều không gian hàng 128 -
    đúng như paper. Các thay đổi so với paper được liệt kê trong phần *Phân tích sai lệch* (preset `light`:
    ResNet18 + stem 3x3, ảnh 32x32, ít epoch hơn).
    Tiến trình được log lên Weights & Biases (project `WANDB_PROJECT`).
    """)
    return


@app.cell
def _(DATA, DATASETS, RESULTS, WANDB_PROJECT, make_cfg, run_experiment):
    runs = {}
    for _name in DATASETS:
        runs[_name] = run_experiment(make_cfg(_name), RESULTS, DATA, wandb_project=WANDB_PROJECT,
                                     group="01_main_experiments")
    {k: {m: round(v, 3) for m, v in r["metrics"].items()} for k, r in runs.items()}
    return (runs,)


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Bảng so sánh với paper

    `dev %` = (ours − paper) / paper × 100. Các dòng baseline khác (DEC, DAC, DCCM, PICA) lấy từ paper
    (nhóm không chạy lại).
    """)
    return


@app.cell
def _(PAPER_TABLE2, compare_with_paper, km_results, pd, runs):
    _rows = []
    for _name, _r in runs.items():
        if _name not in PAPER_TABLE2:
            continue
        _rows.append({"dataset": _name, "method": "CC (ours)", **{
            f"{k.upper()}": round(_r["metrics"][k], 3) for k in ("nmi", "acc", "ari")}})
        _rows.append({"dataset": _name, "method": "K-means (ours, pixels)", **{
            f"{k.upper()}": round(km_results[_name][k], 3) for k in ("nmi", "acc", "ari")}})
        for _m, _v in PAPER_TABLE2[_name].items():
            _rows.append({"dataset": _name, "method": f"{_m} (paper)",
                          "NMI": _v[0], "ACC": _v[1], "ARI": _v[2]})
    table_main = pd.DataFrame(_rows)

    _dev = [{"dataset": n, **compare_with_paper(r["metrics"], PAPER_TABLE2[n]["CC"])}
            for n, r in runs.items() if n in PAPER_TABLE2]
    table_dev = pd.DataFrame(_dev)
    table_main, table_dev
    return table_dev, table_main


@app.cell
def _(RESULTS, mo, runs, table_dev, table_main):
    table_dev.to_csv(f"{RESULTS}/main_deviation.csv", index=False)
    table_main.to_csv(f"{RESULTS}/main_table.csv", index=False)
    _t = {k: round(r["train_time"] / 3600, 2) for k, r in runs.items()}
    mo.md(f"Thời gian huấn luyện (giờ): `{_t}`. Bảng được lưu vào `results/main_table.csv`, "
          f"`results/main_deviation.csv` để chèn vào báo cáo.")
    return


@app.cell
def _(pd, runs):
    _rows, _sz = [], []
    for _n, _r in runs.items():
        for _lab, _k in (("cluster head (argmax)", "metrics_cch"), ("k-means trên ICH", "metrics_kmeans_z")):
            _rows.append({"dataset": _n, "cách gán cụm": _lab,
                          **{m.upper(): round(_r[_k][m], 3) for m in ("nmi", "acc", "ari")}})
        _c = sorted(_r["cluster_sizes"])
        _t = sum(_c)
        _sz.append({"dataset": _n, "số cụm": len(_c), "cụm nhỏ nhất (%)": round(100 * _c[0] / _t, 1),
                    "cụm lớn nhất (%)": round(100 * _c[-1] / _t, 1), "kích thước lý tưởng (%)": round(100 / len(_c), 1)})
    tab_heads, tab_sizes = pd.DataFrame(_rows), pd.DataFrame(_sz)
    tab_heads, tab_sizes
    return tab_heads, tab_sizes


@app.cell
def _(mo):
    mo.md(r"""
    **Nhận xét bảng kết quả** (1 seed, 100 epoch, ResNet18 + stem 3x3, ảnh 32x32):

    * **Vẫn thấp hơn paper**: CIFAR-10 NMI/ACC/ARI = 0.458 / 0.501 / 0.310 so với 0.705 / 0.790 / 0.637
      (lệch −35.1% / −36.5% / −51.3%); CIFAR-100 (20 super-class) = 0.296 / 0.292 / 0.124 so với
      0.431 / 0.429 / 0.266 (lệch −31.2% / −31.9% / −53.5%). Độ lệch **ARI luôn lớn nhất**: ARI đếm theo *cặp mẫu*
      nên nhạy với việc các cụm chưa tách sạch hơn NMI/ACC.
    * **Pipeline đánh giá không có lỗi**: K-means trên pixel của nhóm (0.079 / 0.206 / 0.042 trên CIFAR-10;
      0.084 / 0.135 / 0.028 trên CIFAR-100) gần như trùng số trong paper (0.087 / 0.229 / 0.049 và 0.084 / 0.130 / 0.028).
      Khoảng cách còn lại nằm ở **bản thân CC** (ngân sách huấn luyện, kiến trúc), không phải ở metric/Hungarian.
    * **Vị trí so với các baseline trong paper**: trên CIFAR-10, CC của nhóm vượt DEC và ngang DAC (NMI 0.458 vs 0.396,
      ARI 0.310 vs 0.306, nhưng ACC 0.501 vs 0.522), thua DCCM và PICA. Trên CIFAR-100, nhóm vượt DEC, DAC, và về NMI
      (0.296) vượt DCCM (0.285) và sát PICA (0.310), nhưng ACC/ARI vẫn thấp hơn cả hai (0.292 / 0.124 so với 0.327 / 0.173
      và 0.337 / 0.171). Tức là CC của nhóm đã vào nhóm baseline trung bình–khá của Table 2, chưa tái hiện vị trí dẫn đầu.
    * **Ảnh hưởng của số epoch** (số 30 epoch lấy từ lần chạy trước của nhóm; file kết quả đã được thay bằng bản 100 epoch):

      | | 30 epoch (NMI / ACC / ARI) | 100 epoch (NMI / ACC / ARI) |
      |---|---|---|
      | CIFAR-10 | 0.398 / 0.461 / 0.268 | 0.458 / 0.501 / 0.310 |
      | CIFAR-100 | 0.224 / 0.242 / 0.103 | 0.296 / 0.292 / 0.124 |
      | Fashion-MNIST (notebook 03) | 0.621 / 0.652 / 0.514 | 0.628 / 0.666 / 0.528 |

      Tăng epoch giúp rõ trên CIFAR (NMI +0.060 và +0.072) nhưng gần như không giúp trên Fashion-MNIST (+0.007,
      đã bão hoà từ epoch ~10). Trên CIFAR-10, NMI vẫn tăng chậm ở cuối (0.445 → 0.456 → 0.458 ở epoch 80 / 90 / 100),
      nên huấn luyện lâu hơn nhiều khả năng còn giúp nhưng với lợi ích giảm dần; việc có chạm tới 0.705 hay không
      nhóm **không kiểm chứng được** vì các yếu tố khác (backbone, độ phân giải) cũng khác paper.
    * **Cluster head không vượt k-means trên biểu diễn ICH** (bảng thứ hai ở trên): trên CIFAR-10, k-means trên ICH
      cho 0.493 / 0.550 / 0.367 so với 0.458 / 0.501 / 0.310 của cluster head (hơn +0.035 / +0.049 / +0.057); trên CIFAR-100
      hai cách xấp xỉ nhau (0.285 / 0.297 / 0.134 so với 0.296 / 0.292 / 0.124). Paper cũng chỉ báo cáo chênh lệch rất nhỏ
      giữa hai cách (Table 4: 0.699 vs 0.705 NMI), nên đóng góp chính của CC nằm ở biểu diễn instance-level; ưu điểm của head
      là gán cụm *trực tiếp, online* mà không cần chạy k-means trên cả tập.
    * **Cụm mất cân bằng hơn mong đợi** (bảng kích thước cụm): CIFAR-10 có cụm lớn nhất chiếm 17.1% dữ liệu (lý tưởng 10%);
      CIFAR-100 có một cụm chiếm 19.2% (lý tưởng 5%, gấp ~3.8 lần một lớp thật), nghĩa là một cụm đang gộp nhiều
      super-class, và ACC (ghép một-một) bị phạt. Ở lần chạy 30 epoch cụm lớn nhất của CIFAR-100 chỉ chiếm ~8%, tức mất
      cân bằng tăng theo thời gian huấn luyện. Nhóm đoán nguyên nhân là số hạng entropy chỉ tác động lên xác suất *mềm*
      trong mỗi batch 256 ảnh, chưa đủ để ép *nhãn cứng* cân bằng — đây là giả thuyết chưa kiểm chứng.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Hình tương đồng cặp (tương ứng Fig. 3)

    Với mỗi epoch ta lưu trung bình cosine similarity của cặp positive và negative ở mức instance
    (hàng của ma trận đặc trưng) và mức cluster (cột của $Y$). Kỳ vọng: positive tăng dần, negative thấp.
    """)
    return


@app.cell
def _(DATASETS, plt, runs):
    _h = runs[DATASETS[0]]["history"]
    _ep = [r["epoch"] for r in _h]
    fig3, _ax = plt.subplots(figsize=(6, 3.6))
    for _k, _lab, _st in [("ins_pos", "pos. instance", "-"), ("ins_neg", "neg. instance", "-"),
                          ("clu_pos", "pos. cluster", "--"), ("clu_neg", "neg. cluster", "--")]:
        _ax.plot(_ep, [r[_k] for r in _h], _st, label=_lab)
    _ax.set_xlabel("epoch"); _ax.set_ylabel("mean cosine similarity"); _ax.legend()
    _ax.set_title(f"Pair-wise similarity during training ({DATASETS[0]})")
    fig3.tight_layout()
    fig3
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Nhận xét Fig. 3 (CIFAR-10)**: similarity của cặp *positive* tăng đơn điệu rồi bão hoà dần — mức instance từ 0.64
    (epoch 1) lên 0.82 (epoch 20), 0.85 (epoch 50) và 0.865 (epoch 100); mức cluster từ 0.71 lên 0.86, 0.89 và 0.91.
    Cặp *negative* nhanh chóng về mức rất thấp: instance ≈ 0 từ epoch ~20, cluster giảm từ 0.18 xuống 0.06 rồi 0.04.
    Khoảng cách positive − negative lớn ở cả hai mức, đúng với luận điểm của paper rằng hai loss tách được cặp đồng nhất
    và cặp khác biệt. Hai khác biệt đáng nói: (i) positive instance của nhóm dừng quanh 0.87, trong khi hình của paper
    (ImageNet-10, 1000 epoch) tiến gần 1 — phù hợp với mô hình nhỏ hơn và huấn luyện ngắn hơn; (ii) negative instance của
    nhóm ≈ 0, thấp hơn mức đọc được từ hình paper, có thể do cách đo (ở đây là trung bình cosine trên mọi cặp negative trong
    batch 2N) — nhóm chưa kiểm chứng được cách đo của tác giả.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. Tiến hoá của feature và cluster (tương ứng Fig. 4)

    t-SNE trên không gian ICH (2000 ảnh cố định), màu = cluster do CCH dự đoán. NMI tính trên 2000 ảnh này.
    """)
    return


@app.cell
def _(DATASETS, RESULTS, SNAP, load_arrays, plt, runs):
    from sklearn.manifold import TSNE
    from src.metrics import external_metrics

    _arr = load_arrays(runs[DATASETS[0]]["cfg"]["name"], RESULTS)
    fig4, _axs = plt.subplots(1, len(SNAP), figsize=(3.6 * len(SNAP), 3.6))
    _axs = [_axs] if len(SNAP) == 1 else _axs
    for _ax, _e in zip(_axs, SNAP):
        _z = _arr[f"snap{_e}_z"].astype("float32")
        _p, _y = _arr[f"snap{_e}_pred"], _arr[f"snap{_e}_y"]
        _emb = TSNE(2, init="pca", perplexity=30, random_state=0).fit_transform(_z)
        _ax.scatter(_emb[:, 0], _emb[:, 1], c=_p, cmap="tab20", s=4)
        _ax.set_title(f"epoch {_e} (NMI={external_metrics(_y, _p)['nmi']:.3f})")
        _ax.set_xticks([]); _ax.set_yticks([])
    fig4.tight_layout()
    fig4
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Nhận xét Fig. 4 (CIFAR-10, 2000 ảnh cố định, NMI tính trên chính 2000 ảnh này)**: ở epoch 0 mạng chưa học,
    *toàn bộ* ảnh bị gán vào đúng 1 cluster (NMI = 0) và feature trải thành một đám liên tục — khớp mô tả
    "hầu hết ảnh rơi vào vài cluster" ở đầu quá trình trong paper (thậm chí cực đoan hơn). Đến epoch 20 đã có đủ 10 cluster
    với NMI 0.40; epoch 50: 0.42; epoch 100: 0.46. Các mảng màu tách rõ dần ở *rìa* của đám điểm, còn phần *giữa*
    (các lớp khó như cat/dog/bird/deer) vẫn trộn lẫn — khác với Fig. 4 của paper trên ImageNet-10 (tập dễ hơn, các nhóm
    tách hẳn nhau). Giai đoạn 20 → 100 epoch chỉ tăng thêm 0.06 NMI, khớp với đường cong hội tụ chậm ở trên.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Phân tích lỗi: lớp nào bị nhầm? (bổ sung, không có trong paper)

    Confusion matrix của CIFAR-10 sau khi ghép cluster–lớp bằng Hungarian (chuẩn hoá theo hàng).
    """)
    return


@app.cell
def _(RESULTS, load_arrays, np, plt):
    from src.metrics import hungarian_match

    _a = load_arrays("main_cifar10", RESULTS)
    _y, _p = _a["y"], _a["pred"].astype(int)
    _m = hungarian_match(_y, _p)
    _pm = np.array([_m[int(v)] for v in _p])
    _cm = np.zeros((10, 10))
    np.add.at(_cm, (_y, _pm), 1)
    _cm = _cm / _cm.sum(1, keepdims=True)
    _names = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
    fig_cm10, _ax = plt.subplots(figsize=(6.4, 5.2))
    _ax.imshow(_cm, cmap="Blues", vmin=0, vmax=1)
    _ax.set_xticks(range(10)); _ax.set_xticklabels(_names, rotation=60, ha="right")
    _ax.set_yticks(range(10)); _ax.set_yticklabels(_names)
    for _i in range(10):
        for _j in range(10):
            if _cm[_i, _j] > 0.08:
                _ax.text(_j, _i, f"{_cm[_i, _j]:.2f}", ha="center", va="center", fontsize=7)
    _ax.set_xlabel("cluster (sau Hungarian)"); _ax.set_ylabel("lớp thật")
    _ax.set_title("CIFAR-10: confusion matrix (theo hàng)")
    fig_cm10.tight_layout()
    fig_cm10
    return


@app.cell
def _(mo):
    mo.md(r"""
    **Nhận xét**: lỗi tập trung ở các cặp *giống nhau về ngữ cảnh/hình dạng* chứ không ngẫu nhiên:
    automobile → truck (50% automobile nằm ở cluster của truck) và truck → automobile (35%), ship ↔ airplane (41% và 40%,
    cùng nền xanh trời/nước), cat → frog (33%) và cat → dog (20%), horse → deer (32%) và deer → horse (19%).
    Tốt nhất là frog (recall 0.88), tệ nhất là cat (0.21). Điều này phù hợp với bản chất của instance-level contrastive:
    hai ảnh khác nhau luôn bị coi là negative, nên biểu diễn học được thiên về *màu/nền/bố cục* hơn là *lớp ngữ nghĩa* —
    cluster vì thế gom theo "cảnh" (xe cộ trên đường, vật thể trên nền xanh) hơn là theo lớp.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 8. Phân tích sai lệch so với paper

    | Nguyên nhân khả dĩ | Trong paper | Trong cài đặt của nhóm | Ảnh hưởng dự đoán |
    |---|---|---|---|
    | Số epoch | 1000 | 100 (30 epoch: NMI CIFAR-10 0.398 → 100 epoch: 0.458) | **Lớn nhưng giảm dần**: đường cong NMI đã chậm lại ở cuối |
    | Backbone / độ phân giải | ResNet34 chuẩn, resize 224x224 | ResNet18 + stem 3x3, 32x32 | Vừa: ít tham số và ít chi tiết hơn; không tách riêng được |
    | Augmentation | SimCLR, ColorJitter (không rõ hue) | Cài trên GPU, không hue, crop scale (0.08, 1) | Nhỏ–vừa: positive pair yếu/mạnh hơn bản gốc |
    | Cách forward 2 view | không nêu rõ | gộp 2 view vào một batch 2N (BatchNorm dùng chung thống kê) | Nhỏ, nhưng có thể làm lộ thông tin giữa hai view qua BN |
    | Dấu của số hạng entropy (Eq. 6) | viết "−H(Y)" với H = Σ p log p | dùng dấu *tối đa hoá entropy* (xem `cluster_entropy_reg`) | Ablation B1 (notebook 02) cho thấy bỏ hẳn số hạng này làm cluster mất cân bằng nặng; dấu theo mặt chữ (ngược) nhóm chưa thử, nhưng về lý thuyết sẽ giảm entropy nên không thể ngăn sụp đổ |
    | Mẫu số của Eq. 2 | tổng chạy j=1..N gồm cả cặp (i,i) | loại cặp tự thân (đúng với "2N−2 negative" trong văn bản) | Nhỏ |
    | Seed / khởi tạo | không nêu | `SEED = 0`, 1 lần chạy (chưa có độ lệch chuẩn) | Không đo được |
    | AMP fp16, phiên bản thư viện | không nêu | `amp=True`, PyTorch 2.x | Nhỏ |

    **Kết luận**: kết quả tái hiện đúng *xu hướng định tính* (positive tăng / negative thấp, cluster dần tách, vượt
    k-means pixel rất xa: NMI CIFAR-10 là 0.458 so với 0.079, gấp khoảng 6 lần), nhưng *số tuyệt đối* thấp hơn paper
    31–54% tuỳ độ đo (NMI/ACC lệch ~31–37%, ARI lệch ~51–54%). Nguyên nhân chính nhiều khả năng là ngân sách huấn luyện
    (100 so với 1000 epoch) cộng với backbone/độ phân giải nhỏ hơn; nhóm không tách riêng được đóng góp của từng yếu tố vì
    mỗi lần chạy mất vài giờ trên RTX 4060 Laptop (CIFAR-10 ≈ 4.8 giờ, CIFAR-100 ≈ 7.0 giờ, Fashion-MNIST ≈ 2.7 giờ theo
    đồng hồ thực) và chỉ chạy được 1 seed.
    """)
    return


if __name__ == "__main__":
    app.run()
