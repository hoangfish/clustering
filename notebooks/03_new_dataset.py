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
    from src.metrics import hungarian_match
    from src.trainer import kmeans_baseline, light_config, load_arrays, paper_config, run_experiment
    from src.utils import set_seed
    return (hungarian_match, kmeans_baseline, light_config, load_arrays, load_dataset, mo, np, os,
            paper_config, pd, plt, run_experiment, set_seed)


@app.cell
def _(mo):
    mo.md(r"""
    # Notebook 03 - Đánh giá CC trên tập dữ liệu **không có trong paper**

    Paper chỉ thử trên 6 benchmark ảnh *vật thể tự nhiên* (CIFAR, STL-10, ImageNet-10/Dogs, Tiny-ImageNet).
    Nhóm chọn **Fashion-MNIST** (70 000 ảnh xám 28x28, 10 lớp quần áo/giày dép) vì khác miền dữ liệu:

    * ảnh **xám, độ phân giải thấp, vật thể căn giữa, nền đơn giản** -> augmentation *Grayscale* và
      *ColorJitter* gần như vô dụng (không có màu để bị nhiễu), chỉ còn crop/flip thật sự tạo khác biệt;
    * nhiều lớp **giống nhau về hình dạng** (T-shirt / Shirt / Pullover / Coat) -> cluster-level contrastive
      có phân biệt được không?

    Ngoài ACC/NMI/ARI (có nhãn), ta báo cáo thêm Silhouette, Davies-Bouldin, Calinski-Harabasz (không cần nhãn).
    """)
    return


@app.cell
def _(light_config, os, paper_config, set_seed):
    QUICK = os.environ.get("CC_QUICK") == "1"
    PRESET = os.environ.get("CC_PRESET", "light")
    DATASET = "synthetic" if QUICK else os.environ.get("CC_NEW_DATASET", "fmnist")   # có thể thử "svhn"
    EPOCHS = 2 if QUICK else int(os.environ.get("CC_EPOCHS", 100))
    WANDB_PROJECT = None if QUICK else os.environ.get("WANDB_PROJECT", "contrastive-clustering")
    RESULTS, DATA, SEED = "results", "data", 0
    set_seed(SEED)
    CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker",
                   "Bag", "Boot"] if DATASET == "fmnist" else [str(i) for i in range(10)]

    _kw = dict(name=f"new_{DATASET}", dataset=DATASET, epochs=EPOCHS, seed=SEED,
               eval_every=max(1, EPOCHS // 10), snapshot_epochs=(EPOCHS,))
    if QUICK:
        _kw.update(subset=256, batch_size=64, amp=False, eval_every=1)
    cfg_new = (light_config if PRESET == "light" else paper_config)(**_kw)
    return CLASS_NAMES, DATA, DATASET, QUICK, RESULTS, SEED, WANDB_PROJECT, cfg_new


@app.cell
def _(DATA, DATASET, QUICK, load_dataset, np, plt):
    _d = load_dataset(DATASET, DATA, subset=2000 if QUICK else None)
    _y = _d.y_eval.numpy()
    fig_samples, _axs = plt.subplots(2, 10, figsize=(12, 2.8))
    for _c in range(10):
        _idx = np.where(_y == _c)[0][:2]
        for _r, _i in enumerate(_idx):
            _axs[_r, _c].imshow(_d.x_eval[_i].permute(1, 2, 0).numpy())
            _axs[_r, _c].axis("off")
    fig_samples.suptitle(f"{DATASET}: {len(_y)} ảnh, {_d.n_clusters} lớp (mỗi cột một lớp)")
    fig_samples
    return


@app.cell
def _(DATA, DATASET, QUICK, SEED, kmeans_baseline, load_dataset):
    km = kmeans_baseline(load_dataset(DATASET, DATA, subset=2000 if QUICK else None), seed=SEED)
    km
    return (km,)


@app.cell
def _(DATA, RESULTS, WANDB_PROJECT, cfg_new, run_experiment):
    res = run_experiment(cfg_new, RESULTS, DATA, wandb_project=WANDB_PROJECT, group="03_new_dataset")
    res["metrics"]
    return (res,)


@app.cell
def _(mo):
    mo.md(r"""
    ## So sánh

    Lưu ý: Silhouette/DB/CH của **k-means pixel** tính trong không gian pixel (3072-d), còn của **CC** tính
    trong không gian ICH 128-d đã chuẩn hoá L2 -> chỉ nên so sánh *thứ tự* một cách thận trọng.
    Dòng *CC + k-means trên ICH* cho biết nếu bỏ CCH và chỉ dùng biểu diễn thì kết quả ra sao.
    """)
    return


@app.cell
def _(DATASET, RESULTS, km, pd, res):
    tab_new = pd.DataFrame({
        "k-means (raw pixels)": km,
        "CC (cluster head argmax)": res["metrics_cch"],
        "CC + k-means on ICH": res["metrics_kmeans_z"],
    }).T.round(3)
    tab_new.to_csv(f"{RESULTS}/new_dataset_{DATASET}.csv")
    tab_new
    return


@app.cell
def _(CLASS_NAMES, hungarian_match, load_arrays, np, plt, res, RESULTS):
    _a = load_arrays(res["cfg"]["name"], RESULTS)
    _y, _p = _a["y"], _a["pred"].astype(int)
    _map = hungarian_match(_y, _p)
    _pm = np.array([_map[int(v)] for v in _p])
    _k = int(max(_y.max(), _pm.max())) + 1
    _cm = np.zeros((_k, _k), dtype=int)
    np.add.at(_cm, (_y, _pm), 1)
    _cmn = _cm / _cm.sum(1, keepdims=True).clip(1)

    fig_cm, _axs = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    _axs[0].imshow(_cmn, cmap="Blues", vmin=0, vmax=1)
    _names = CLASS_NAMES[:_k]
    _axs[0].set_xticks(range(_k)); _axs[0].set_xticklabels(_names, rotation=60, ha="right")
    _axs[0].set_yticks(range(_k)); _axs[0].set_yticklabels(_names)
    for _i in range(_k):
        for _j in range(_k):
            if _cmn[_i, _j] > 0.05:
                _axs[0].text(_j, _i, f"{_cmn[_i, _j]:.2f}", ha="center", va="center", fontsize=7)
    _axs[0].set_xlabel("cluster (sau Hungarian matching)"); _axs[0].set_ylabel("lớp thật")
    _axs[0].set_title("Confusion matrix (chuẩn hoá theo hàng)")
    _axs[1].barh(_names, np.diag(_cmn)); _axs[1].set_xlabel("recall theo lớp"); _axs[1].set_xlim(0, 1)
    _axs[1].set_title("Lớp nào dễ / khó?")
    fig_cm.tight_layout()
    fig_cm
    return


@app.cell
def _(RESULTS, load_arrays, plt, res):
    from sklearn.manifold import TSNE

    _a = load_arrays(res["cfg"]["name"], RESULTS)
    _e = res["cfg"]["epochs"]
    _emb = TSNE(2, init="pca", random_state=0).fit_transform(_a[f"snap{_e}_z"].astype("float32"))
    fig_tsne, _axs = plt.subplots(1, 2, figsize=(10, 4.2))
    _axs[0].scatter(_emb[:, 0], _emb[:, 1], c=_a[f"snap{_e}_y"], cmap="tab10", s=4)
    _axs[0].set_title("t-SNE (ICH) - nhãn thật")
    _axs[1].scatter(_emb[:, 0], _emb[:, 1], c=_a[f"snap{_e}_pred"], cmap="tab10", s=4)
    _axs[1].set_title("t-SNE (ICH) - cluster dự đoán")
    for _ax in _axs:
        _ax.set_xticks([]); _ax.set_yticks([])
    fig_tsne.tight_layout()
    fig_tsne
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Nhận xét (Fashion-MNIST, 100 epoch, ResNet18, ảnh 28x28 được resize lên 32x32)

    * **CC hoạt động tốt ngoài phạm vi paper**: ACC / NMI / ARI = 0.666 / 0.628 / 0.528, hơn k-means trên pixel
      (0.540 / 0.512 / 0.374) lần lượt +0.126 / +0.116 / +0.154. Mức cải thiện nhỏ hơn CIFAR-10 cả về **tuyệt đối**
      (+0.295 ACC trên CIFAR-10: 0.501 so với 0.206) lẫn **tương đối** (×1.2 so với ×2.4 ACC), vì k-means trên pixel đã khá
      mạnh với ảnh xám, căn giữa, nền đơn giản — pixel của Fashion-MNIST mang nhiều thông tin lớp hơn pixel của CIFAR.
      NMI 0.628 cũng cao hơn hẳn CIFAR-10 của chính nhóm (0.458).
    * **Hội tụ rất sớm**: NMI đã là 0.623 ở epoch 10 và chỉ dao động 0.620–0.637 đến epoch 100 (0.628 cuối). Tăng
      epoch gần như không giúp (30 epoch trước đó: 0.621) — khác hẳn CIFAR, nơi 30 → 100 epoch tăng NMI 0.06–0.07.
    * **Đầu CCH vượt "k-means trên ICH"**: ACC 0.666 vs 0.625, ARI 0.528 vs 0.469 (ngược với CIFAR-10, nơi k-means trên ICH
      tốt hơn). Silhouette 0.174 vs 0.177 và Davies-Bouldin 2.28 vs 2.37 của hai cách gần như bằng nhau;
      Calinski-Harabasz của k-means pixel (1264) cao hơn là điều bình thường vì k-means tối ưu chính phương sai trong cụm của
      không gian đó — các độ đo không nhãn này **không so sánh trực tiếp** giữa hai không gian khác nhau.
    * **Lớp dễ / khó rất tách biệt**: Trouser 0.96, Boot 0.94, Sandal / Bag 0.93, Sneaker 0.82 — các lớp có hình dạng đặc
      trưng gần như được phát hiện hoàn hảo. Khó nhất là nhóm đồ mặc thân trên: Dress 0.22, Shirt 0.29, Pullover 0.45,
      T-shirt 0.51, Coat 0.60. Cụ thể Dress bị gán sang cụm T-shirt (35%) và Pullover (20%); Shirt tản ra Coat (21%), Dress
      (20%), Pullover (15%), T-shirt (14%); T-shirt → Dress (27%); Pullover → Coat (24%) và Shirt (22%). Các nhầm lẫn này
      hợp lý theo trực giác thị giác (cùng silhouette, chỉ khác tay áo / độ dài / hoạ tiết); nhiều khả năng khó với
      instance-contrastive vì augmentation crop/flip không dạy mạng phân biệt chi tiết nhỏ như thế.
    * **Cân bằng cụm**: kích thước cụm dự đoán 6 133–7 831 (thật: 7 000 mỗi lớp) — số hạng entropy giữ cụm cân bằng tốt
      trên tập này (so với CIFAR-100 ở notebook 01). Đây cũng là *giả định ngầm* của CC (lớp xấp xỉ cân bằng):
      Fashion-MNIST cân bằng hoàn hảo nên giả định luôn thoả; trên dữ liệu mất cân bằng nặng, số hạng này sẽ ép chia nhỏ
      lớp lớn / gộp lớp nhỏ (xem B3 ở notebook 02).
    * **Giả thuyết chưa kiểm chứng**: Fashion-MNIST là ảnh xám nên Grayscale và ColorJitter gần như không tạo khác biệt
      hữu ích, chỉ crop/flip còn tác dụng — nhóm *chưa* chạy ablation để xác nhận điều này.
    * **Giới hạn**: 1 seed, ảnh 28x28 bị phóng lên 32x32; trong t-SNE (2000 ảnh) giày dép, quần và túi tách thành các
      "đảo" riêng, còn nhóm đồ thân trên chồng lấn nhau ở góc trên-trái, khớp với confusion matrix.
    """)
    return


if __name__ == "__main__":
    app.run()
