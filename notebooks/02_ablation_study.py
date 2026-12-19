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
    from src.trainer import light_config, paper_config, run_experiment
    from src.utils import PAPER_AUG, PAPER_BACKBONE, PAPER_HEADS, set_seed
    return (PAPER_AUG, PAPER_BACKBONE, PAPER_HEADS, light_config, mo, np, os, paper_config, pd,
            plt, run_experiment, set_seed)


@app.cell
def _(mo):
    mo.md(r"""
    # Notebook 02 - Ablation study

    **Phần A - ablation của paper (Table 3, 4, 5)**: tầm quan trọng của augmentation, của từng head
    (ICH / CCH) và của backbone.

    **Phần B - ablation tự thiết kế (không có trong paper)**:

    1. *Bỏ số hạng entropy* trong $\mathcal{L}_{clu}$ ($\lambda_{ent}=0$) - kiểm chứng khẳng định
       "tránh nghiệm tầm thường: hầu hết mẫu rơi vào một cluster".
    2. *Quét nhiệt độ cluster-level* $\tau_C \in \{0.5, 1.0, 2.0\}$ - paper cố định $\tau_C=1$ mà không biện luận.
    3. *Chọn sai số cụm* $M \in \{5, 10, 20\}$ khi số lớp thật là 10 - phương pháp có cần biết trước $M$ chính xác không?

    Vì mỗi lần chạy khá tốn GPU, ablation dùng **ngân sách nhỏ hơn** (ít epoch + tập con) và so sánh
    *xu hướng tương đối* với run cơ sở (cùng ngân sách) thay vì so số tuyệt đối với paper.
    """)
    return


@app.cell
def _(light_config, os, paper_config, set_seed):
    QUICK = os.environ.get("CC_QUICK") == "1"
    PRESET = os.environ.get("CC_PRESET", "light")
    DATASET = "synthetic" if QUICK else os.environ.get("CC_ABL_DATASET", "cifar10")
    ABL_EPOCHS = 1 if QUICK else int(os.environ.get("CC_ABL_EPOCHS", 100))
    ABL_SUBSET = 128 if QUICK else int(os.environ.get("CC_ABL_SUBSET", 20000))   # 0/None -> full data
    RUN_BACKBONE = os.environ.get("CC_ABL_BACKBONE", "0") == "1"                   # Table 5 (tốn thêm 1-2 run)
    WANDB_PROJECT = None if QUICK else os.environ.get("WANDB_PROJECT", "contrastive-clustering")
    RESULTS, DATA, SEED = "results", "data", 0
    set_seed(SEED)

    def run_cfg(name, **kw):
        """Tạo Config cho ablation: cùng dataset/epoch/subset, chỉ khác tham số trong `kw`."""
        base = dict(name=f"abl_{name}", dataset=DATASET, epochs=ABL_EPOCHS, subset=ABL_SUBSET or None,
                    seed=SEED, eval_every=max(1, ABL_EPOCHS // 5))
        if QUICK:
            base.update(batch_size=64, amp=False, eval_every=1)
        base.update(kw)
        return (light_config if PRESET == "light" else paper_config)(**base)

    print(DATASET, "epochs", ABL_EPOCHS, "subset", ABL_SUBSET)
    return (ABL_EPOCHS, DATA, QUICK, RESULTS, RUN_BACKBONE, WANDB_PROJECT, run_cfg)


@app.cell
def _(DATA, RESULTS, RUN_BACKBONE, WANDB_PROJECT, run_cfg, run_experiment):
    def go(name, **kw):
        """Chạy (hoặc đọc cache) một cấu hình ablation, trả về dict kết quả."""
        return run_experiment(run_cfg(name, **kw), RESULTS, DATA, wandb_project=WANDB_PROJECT,
                              group="02_ablation_study")

    base = go("base")
    # ---- Phần A: ablation của paper
    A_aug = {"two_aug": base, "one_aug": go("one_aug", aug_mode="one_aug"), "none": go("no_aug", aug_mode="none")}
    A_head = {"both": base, "ins_only": go("ins_only", loss_mode="ins_only"),
              "clu_only": go("clu_only", loss_mode="clu_only")}
    A_bb = {}
    if RUN_BACKBONE:
        A_bb = {b: go(f"bb_{b}", backbone=b) for b in ("resnet18", "resnet34", "resnet50")}
    # ---- Phần B: ablation tự thiết kế
    B_ent = {1.0: base, 0.0: go("ent0", entropy_weight=0.0)}
    B_tau = {0.5: go("tauC_0.5", tau_clu=0.5), 1.0: base, 2.0: go("tauC_2.0", tau_clu=2.0)}
    B_m = {5: go("M5", n_clusters=5), 10: base, 20: go("M20", n_clusters=20)}
    return A_aug, A_bb, A_head, B_ent, B_m, B_tau


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần A - Ablation của paper

    Paper báo cáo với ngân sách đầy đủ (1000 epoch), nhóm dùng ngân sách nhỏ nên **so sánh mức giảm so với
    run đầy đủ ("Δ vs full")** ở hai phía: nếu xu hướng giống nhau thì kết luận của paper được tái hiện.
    """)
    return


@app.cell
def _(PAPER_AUG, PAPER_BACKBONE, PAPER_HEADS, A_aug, A_bb, A_head, pd):
    def paper_vs_ours(ours: dict, paper: dict, ref: str) -> pd.DataFrame:
        """Bảng NMI/ACC/ARI của nhóm và của paper, kèm Δ so với cấu hình tham chiếu `ref`."""
        rows = []
        for k, r in ours.items():
            m = r["metrics"]
            row = {"setting": k}
            for i, n in enumerate(("nmi", "acc", "ari")):
                row[f"{n.upper()} ours"] = round(m[n], 3)
                row[f"{n.upper()} paper"] = paper[k][i]
                row[f"Δ{n.upper()} ours"] = round(m[n] - ours[ref]["metrics"][n], 3)
                row[f"Δ{n.upper()} paper"] = round(paper[k][i] - paper[ref][i], 3)
            rows.append(row)
        return pd.DataFrame(rows)

    tab_aug = paper_vs_ours(A_aug, PAPER_AUG, "two_aug")      # Table 3
    tab_head = paper_vs_ours(A_head, PAPER_HEADS, "both")      # Table 4
    tab_bb = paper_vs_ours(A_bb, PAPER_BACKBONE, "resnet34") if A_bb else None  # Table 5
    tab_aug, tab_head, tab_bb
    return paper_vs_ours, tab_aug, tab_bb, tab_head


@app.cell
def _(RESULTS, mo, tab_aug, tab_bb, tab_head):
    tab_aug.to_csv(f"{RESULTS}/ablation_A_aug.csv", index=False)
    tab_head.to_csv(f"{RESULTS}/ablation_A_head.csv", index=False)
    if tab_bb is not None:
        tab_bb.to_csv(f"{RESULTS}/ablation_A_backbone.csv", index=False)
    mo.md(r"""
    **Nhận xét Phần A** (CIFAR-10, 20 000 ảnh, 100 epoch, ResNet18; "Δ" là mức giảm so với cấu hình đầy đủ):

    * **Augmentation (Table 3)** — cùng chiều với paper nhưng *yếu hơn nhiều*. Chỉ augment một view: NMI giảm 0.027
      (paper: 0.075), ACC giảm 0.017 (paper: 0.100), ARI giảm 0.022 (paper: 0.104). Có thể vì ảnh gốc 32x32 vẫn là một
      view "sạch" tốt để so với view đã crop/jitter, nhưng nhóm chưa kiểm chứng. Không augment: NMI 0.065 / ACC 0.181 /
      ARI 0.038 — gần "mức sàn" của paper (0.045 / 0.169 / 0.022). Log huấn luyện cho thấy lý do: khi $x^a=x^b$ similarity
      của cặp positive luôn bằng 1.0 (`ins_pos`, `clu_pos` = 1.0 ở epoch cuối) nên loss chỉ còn đẩy negative ra xa,
      không có tín hiệu "cái gì giống nhau". Đáng chú ý: cluster vẫn *cân bằng* (1521–3130 ảnh/cụm) nhờ số hạng entropy,
      nhưng nội dung vô nghĩa — cân bằng không đồng nghĩa với đúng.
    * **Hai head (Table 4)** — kết quả **khác paper**. ICH-only (k-means trên không gian hàng) cho NMI 0.400 / ACC 0.507 /
      ARI 0.305, tức so với bản đầy đủ (0.410 / 0.468 / 0.273) là NMI −0.009 nhưng **ACC +0.039, ARI +0.032**, trong khi
      paper báo cáo ICH-only kém nhẹ ở cả ba độ đo (−0.006 / −0.008 / −0.021). Xu hướng này nhất quán với run chính trên
      CIFAR-10 (k-means trên ICH hơn cluster head 0.049 ACC), nhưng vẫn chỉ là một seed. Vậy trong ngân sách của nhóm,
      phần lớn chất lượng đến từ *instance-level contrastive*, và cluster head không giúp thêm về độ chính xác — giá trị
      của nó là cho ra phân hoạch trực tiếp. CCH-only kém hẳn: NMI −0.229 / ACC −0.199 (paper: −0.113 / −0.133), khoảng
      cách của nhóm lớn hơn paper. Lưu ý với ICH-only, đầu CCH không được huấn luyện nên cluster do argmax của nó suy biến
      (15 017/20 000 ảnh vào một cụm, 3 cụm rỗng); vì vậy số liệu ICH-only lấy từ k-means trên ICH (đúng cách paper làm).
    * Phần Table 5 (độ sâu backbone) **không chạy** (`CC_ABL_BACKBONE=0`) để tiết kiệm GPU.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Phần B - Ablation tự thiết kế
    ### B1. Bỏ số hạng entropy

    Không có $\lambda_{ent}\,(\log M - H(P))$, CCH có thể gán gần như mọi mẫu vào vài cluster. Ta so sánh
    kích thước cluster đã sắp xếp và các độ đo.
    """)
    return


@app.cell
def _(B_ent, np, pd, plt):
    _rows = []
    fig_b1, _axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for _w, _r in B_ent.items():
        _s = np.sort(_r["cluster_sizes"])[::-1]
        _axs[0].plot(_s, marker="o", label=f"entropy weight = {_w}")
        _p = _s / _s.sum()
        _rows.append({"entropy weight": _w, **{k: round(v, 3) for k, v in _r["metrics"].items()
                                              if k in ("acc", "nmi", "ari")},
                      "non-empty clusters": int((_s > 0).sum()),
                      "largest cluster %": round(100 * _p[0], 1),
                      "assignment entropy": round(float(-(_p[_p > 0] * np.log(_p[_p > 0])).sum()), 3)})
    _axs[0].set_xlabel("cluster rank"); _axs[0].set_ylabel("size"); _axs[0].legend()
    _axs[0].set_title("Sorted cluster sizes")
    for _w, _r in B_ent.items():
        _axs[1].plot([h["epoch"] for h in _r["history"]], [h["ent"] for h in _r["history"]],
                     label=f"entropy weight = {_w}")
    _axs[1].set_xlabel("epoch"); _axs[1].set_ylabel("log M - H(P) (lower = more balanced)")
    _axs[1].legend(); fig_b1.tight_layout()
    tab_b1 = pd.DataFrame(_rows)
    tab_b1, fig_b1
    return (tab_b1,)


@app.cell
def _(mo):
    mo.md(r"""
    ### B2. Nhiệt độ cluster-level $\tau_C$ và B3. Số cụm $M$ sai
    """)
    return


@app.cell
def _(B_m, B_tau, RESULTS, pd, tab_b1):
    def _summ(d, key):
        return pd.DataFrame([{key: k, **{m: round(r["metrics"][m], 3) for m in
                              ("acc", "nmi", "ari", "silhouette", "davies_bouldin", "calinski_harabasz")},
                              "non-empty clusters": sum(c > 0 for c in r["cluster_sizes"])}
                             for k, r in d.items()])

    tab_b2 = _summ(B_tau, "tau_C")
    tab_b3 = _summ(B_m, "M (true = 10)")
    tab_b1.to_csv(f"{RESULTS}/ablation_B1_entropy.csv", index=False)
    tab_b2.to_csv(f"{RESULTS}/ablation_B2_tauC.csv", index=False)
    tab_b3.to_csv(f"{RESULTS}/ablation_B3_M.csv", index=False)
    tab_b2, tab_b3
    return


@app.cell
def _(mo):
    mo.md(r"""
    ### Nhận xét Phần B

    **B1 - Bỏ entropy (kết quả mạnh nhất của ablation tự thiết kế).** Với $\lambda_{ent}=0$: ACC 0.468 → 0.308,
    NMI 0.410 → 0.284, ARI 0.273 → **0.046** (giảm ~83%), cụm lớn nhất chiếm **64.9%** dữ liệu (so với 15.0%), cụm nhỏ nhất
    chỉ 237 ảnh (1.2%), entropy của phân bố cụm giảm từ 2.282 xuống 1.338 (tối đa là $\ln 10 = 2.303$) và Silhouette gần 0
    (0.011). Cả 10 cụm vẫn "không rỗng" nên đây là sụp đổ *một phần* chứ không hoàn toàn. Khẳng định của paper "số hạng
    này tránh nghiệm tầm thường" được xác nhận, và ARI là độ đo phản ánh rõ nhất. Đường `ent` ($\ln M - H$, càng thấp
    càng cân bằng) của run không-entropy dao động 1.4–1.9 suốt quá trình, trong khi run cơ sở chỉ ≈ 0.01 — contrastive loss
    một mình không đủ để cân bằng cụm.

    **B2 - Nhiệt độ $\tau_C$ ∈ {0.5, 1, 2}.** Gần như **không nhạy**: NMI 0.407 / 0.410 / 0.409, ACC 0.466 / 0.468 / 0.466,
    ARI 0.268 / 0.273 / 0.268 — chênh lệch ≤ 0.005, nằm trong mức nhiễu của một seed. Độ đo *không nhãn* đổi nhẹ và đơn
    điệu: $\tau_C$ nhỏ cho Davies-Bouldin tốt hơn (1.90 → 1.92 → 2.03), Calinski-Harabasz cao hơn (715 → 683 → 626) và
    Silhouette cao hơn (0.161 → 0.159 → 0.146), nhưng **không chuyển thành NMI/ACC cao hơn** — không nên dùng DB/CH để
    chọn $\tau_C$ khi mục tiêu là khớp nhãn thật. Việc paper cố định $\tau_C=1$ là hợp lý.

    **B3 - Sai số cụm $M$ ∈ {5, 10, 20} (số lớp thật = 10).** NMI gần như phẳng (0.420 / 0.410 / 0.411) nhưng ACC thì
    không (0.394 / 0.468 / 0.350), vì ACC dùng ghép một-một nên bị giới hạn trần: với $M=5$ ACC tối đa chỉ 0.5 (đạt 79%),
    còn với $M=20$ chỉ 10 cụm được ghép nên bị phạt. ARI 0.276 / 0.273 / 0.245. Điểm đáng chú ý nhất: ở $M=20$ cả 20 cụm
    đều không rỗng (592–2014 ảnh), ở $M=5$ cũng đủ 5 cụm (2549–6358) — số hạng entropy **ép dùng đủ M cụm**, nên CC không
    thể "tắt" cụm thừa mà buộc phải chẻ nhỏ lớp thật (hoặc gộp lớp khi M thiếu). Thêm một cạm bẫy: độ đo không nhãn *tốt
    lên khi M tăng* (Silhouette 0.121 → 0.159 → 0.173, Davies-Bouldin 2.58 → 1.92 → 1.70), nên chúng không thể dùng để tìm
    số cụm đúng. Hạn chế: phương pháp cần biết trước $M$ khá chính xác.

    **Hạn chế của ablation**: 100 epoch, tập con 20 000 ảnh, một seed; số tuyệt đối thấp hơn paper nên chỉ nên đọc *xu
    hướng tương đối* (so với run cơ sở cùng ngân sách). Hướng mở rộng: chạy nhiều seed để có độ lệch chuẩn, và thử dấu
    entropy theo mặt chữ của Eq. 6.
    """)
    return


if __name__ == "__main__":
    app.run()
