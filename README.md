# Contrastive Clustering (Li et al., AAAI 2021) - Tái hiện thực nghiệm

Đồ án Khai thác dữ liệu - *Phân cụm và ứng dụng*.
Bài báo: **Contrastive Clustering**, Y. Li, P. Hu, Z. Liu, D. Peng, J. T. Zhou, X. Peng - arXiv:2009.09687
(AAAI 2021, CORE A\*). Bản PDF: [`paper/paper.pdf`](paper/paper.pdf). Báo cáo: `Report.pdf` (đặt ở thư mục gốc).

Toàn bộ thuật toán được **cài đặt lại từ đầu** theo mô tả trong bài báo (không sao chép mã nguồn của tác giả).

## Thành viên

| Họ tên | MSSV |
|---|---|
| Phạm Hoàng Phúc | 24127502 |

Mã nguồn: https://github.com/hoangfish/clustering

## Phân công và tiến độ

Nhóm một thành viên nên mọi hạng mục đều do Phúc thực hiện, có dùng AI hỗ trợ viết code và báo cáo theo quy định của đề.

| Hạng mục | Công việc | Người làm | Tiến độ |
|---|---|---|---|
| Chuẩn bị | Chọn bài báo, đọc bài gốc, nắm phương pháp và các công thức | Phúc | 100% |
| Cài đặt (`src/`) | Backbone ResNet và hai đầu ICH, CCH; loss NT-Xent theo hàng và theo cột, số hạng entropy | Phúc | 100% |
| | Augmentation trên GPU (5 phép), vòng huấn luyện có cache và resume | Phúc | 100% |
| | Các độ đo: ACC (Hungarian), NMI, ARI, Silhouette, Davies-Bouldin, Calinski-Harabasz | Phúc | 100% |
| Thực nghiệm 1 (notebook 01) | Tái hiện CIFAR-10 và CIFAR-100, bảng so sánh với paper kèm độ lệch tương đối | Phúc | 100% |
| | Đường tương đồng cặp, t-SNE theo epoch, confusion matrix, phân tích sai lệch | Phúc | 100% |
| Thực nghiệm 2 (notebook 02) | Ablation của paper: augmentation và hai đầu tương phản | Phúc | 100% |
| | Ablation tự thiết kế: số hạng entropy, nhiệt độ $\tau_C$, số cụm $M$ | Phúc | 100% |
| Thực nghiệm 3 (notebook 03) | Fashion-MNIST: so với k-means trên pixel, phân tích theo từng lớp | Phúc | 100% |
| Theo dõi thực nghiệm | Track toàn bộ run lên W&B, dọn run cũ, đặt project công khai | Phúc | 100% |


Mã nguồn: https://github.com/hoangfish/clustering

## Cài đặt và chạy

Yêu cầu Python >= 3.9. Tốt nhất có GPU NVIDIA (kết quả nộp được chạy trên RTX 4060 Laptop 8 GB).

```bash
pip install -r requirements.txt
marimo edit notebooks/01_main_experiments.py     # xem/chạy tương tác (hoặc 02, 03)
python notebooks/01_main_experiments.py          # chạy dạng script, chỉ ghi kết quả vào results/
```

* Dataset (CIFAR-10, CIFAR-100, Fashion-MNIST) **tự tải** bằng torchvision vào `data/` ở lần chạy đầu.
* **Kết quả đã chạy xong được lưu sẵn trong `results/`** (`*.json`, `*.npz`, `*.csv`). Các notebook mặc định dùng
  đúng cấu hình đã chạy (100 epoch), nên *Run All* chỉ đọc lại cache, không huấn luyện lại (vẫn cần dataset để vẽ hình
  augmentation và chạy k-means baseline trên pixel). Muốn huấn luyện lại từ đầu: xoá file tương ứng trong `results/`
  hoặc đổi tham số bên dưới.
* Nếu phiên chạy bị ngắt, run đang dở tự **resume** từ checkpoint (`results/ckpt/`).
* Xuất bảng/hình ra HTML: `marimo export html notebooks/01_main_experiments.py -o results/01.html`.

Biến môi trường (đều có mặc định):

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `CC_EPOCHS` | 100 | số epoch của notebook 01 và 03 (paper: 1000) |
| `CC_ABL_EPOCHS` / `CC_ABL_SUBSET` | 100 / 20000 | epoch và số ảnh dùng cho ablation (notebook 02) |
| `CC_PRESET` | `light` | `light` (ResNet18, 32x32) hoặc `paper` (ResNet34, 224x224, rất nặng) |
| `CC_DATASETS` | `cifar10,cifar100` | dataset của notebook 01 |
| `CC_NEW_DATASET` | `fmnist` | dataset của notebook 03 (`fmnist` hoặc `svhn`) |
| `CC_ABL_BACKBONE` | 0 | `1` để chạy thêm ablation độ sâu backbone (Table 5) |
| `WANDB_PROJECT`, `WANDB_MODE` | `contrastive-clustering`, - | tên project / `offline` / `disabled` |
| `CC_QUICK` | - | `1` chạy thử cực nhanh trên dữ liệu synthetic (chỉ để kiểm tra code) |

Lưu ý khi dùng `cmd` của Windows: viết `set WANDB_MODE=offline&& python ...` (không có dấu cách trước `&&`).

## Bảng ánh xạ notebook - Colab - W&B

Do Molab đang có danh sách chờ, nhóm đưa các notebook lên Google Colab theo hướng dẫn của giảng viên. Bản gốc vẫn là
notebook marimo (`notebooks/*.py`); bản Colab (`colab/*.ipynb`) được xuất từ chính các file đó bằng
`marimo export ipynb`, thêm một ô đầu để tải repo và cài thư viện. Các notebook Colab đã chạy xong được lưu trên
Google Drive (chia sẻ **Anyone with the link → Viewer**), có thể mở xem trực tiếp kết quả đã chạy.

| Notebook (marimo) | Nội dung | Colab (Google Drive) | W&B |
|---|---|---|---|
| [`notebooks/01_main_experiments.py`](notebooks/01_main_experiments.py) | Table 2 (CIFAR-10/100), Fig. 3, Fig. 4, phân tích lỗi, phân tích sai lệch | [Mở notebook 1](https://drive.google.com/file/d/1EnlzQy8cIo-HNtkEfff2Ijlq4_r-FE_L/view?usp=sharing) | group `01_main_experiments` |
| [`notebooks/02_ablation_study.py`](notebooks/02_ablation_study.py) | Ablation của paper (Table 3-4) + ablation tự thiết kế (entropy, nhiệt độ tau_C, số cụm M) | [Mở notebook 2](https://drive.google.com/file/d/1x5dR4HmHNekdW0Wg6-zKxp5FFmXlddau/view?usp=sharing) | group `02_ablation_study` |
| [`notebooks/03_new_dataset.py`](notebooks/03_new_dataset.py) | Dataset mới: Fashion-MNIST | [Mở notebook 3](https://drive.google.com/file/d/1x5dR4HmHNekdW0Wg6-zKxp5FFmXlddau/view?usp=sharing) <!-- TODO: link này đang trùng notebook 2, thay bằng link đúng của notebook 3 --> | group `03_new_dataset` |

Bản dự phòng (mở thẳng từ GitHub, chạy lại từ đầu trên Colab):
[01](https://colab.research.google.com/github/hoangfish/clustering/blob/main/colab/01_main_experiments.ipynb) ·
[02](https://colab.research.google.com/github/hoangfish/clustering/blob/main/colab/02_ablation_study.ipynb) ·
[03](https://colab.research.google.com/github/hoangfish/clustering/blob/main/colab/03_new_dataset.ipynb)

Để chạy lại trên Colab chỉ cần chọn **Runtime → Run all** (runtime CPU mặc định là đủ). Các notebook đọc lại kết quả đã chạy sẵn trong
`results/` nên không huấn luyện lại; lần chạy đầu sẽ tải dataset và chạy k-means baseline nên mất vài phút.

**Project W&B (tổng):** https://forge.coreweave.com/wandb/hoangphucpham1973-vnuhcm-university-of-science-hcmus-/contrastive-clustering/reports/Contrastive-Clustering-Experiments--VmlldzoxODQ2MDEyMw?accessToken=hefl0l4qvhdgvr9bzcihaw5j6trs3dra03z6aqz5qlr30xm0b4j92q1c9cp37pym
Vì trường không cấp được quyền public để share và nhóm cũng có thử tạo WB cá nhân nhưng vẫn không thể set Project visibility: Public được nên nhóm đưa lại những biểu đồ cần vào W&B.pdf trong project (nhóm có thể sẽ tìm cách để public nếu có thể) (link tổng ở trên cũng có thể xem report được )
Mỗi run được đặt tên theo `results/<tên>.json` (ví dụ `main_cifar10`, `abl_ent0`, `new_fmnist`). Nếu trên W&B còn các run cũ
của những lần chạy thử (ví dụ bản 30 epoch), kết quả chính thức là các run **100 epoch** tương ứng với file trong `results/`.

## Kết quả chính (1 seed, 100 epoch, ResNet18 + stem 3x3, ảnh 32x32)

| Dataset | | NMI | ACC | ARI |
|---|---|---|---|---|
| CIFAR-10 | CC (nhóm) | 0.458 | 0.501 | 0.310 |
| | CC (paper, 1000 epoch) | 0.705 | 0.790 | 0.637 |
| | độ lệch tương đối | -35.1% | -36.5% | -51.3% |
| CIFAR-100 (20 lớp) | CC (nhóm) | 0.296 | 0.292 | 0.124 |
| | CC (paper) | 0.431 | 0.429 | 0.266 |
| | độ lệch tương đối | -31.2% | -31.9% | -53.5% |
| Fashion-MNIST (mới) | CC (nhóm) | 0.628 | 0.666 | 0.528 |
| | k-means pixel (nhóm) | 0.512 | 0.540 | 0.374 |

Chi tiết, kèm phân tích sai lệch và ablation, nằm trong các notebook và `results/*.csv`.

## Cấu trúc thư mục

```
README.md  Report.pdf  requirements.txt
paper/paper.pdf                 # bài báo gốc
notebooks/01_main_experiments.py, 02_ablation_study.py, 03_new_dataset.py   # marimo
colab/01_main_experiments.ipynb, 02_ablation_study.ipynb, 03_new_dataset.ipynb   # bản Colab (xuất từ marimo)
src/model.py      # CC: backbone, ICH, CCH, loss (NT-Xent hàng/cột, entropy)
src/trainer.py    # vòng huấn luyện, cache, resume, k-means baseline
src/augment.py    # augmentation trên GPU (5 phép của paper)
src/data.py       # nạp dataset
src/metrics.py    # ACC (Hungarian), NMI, ARI, Silhouette, Davies-Bouldin, Calinski-Harabasz
src/utils.py      # số liệu của paper, logger W&B, seed
results/          # json/npz/csv kết quả + file HTML xuất từ notebook
data/             # dataset (tự tải; không đưa lên git)
```

## Ghi chú trung thực về cài đặt

Các điểm khác paper(đã phân tích trong notebook 01, mục 8):

* **Ngân sách thấp hơn nhiều**: ResNet18 + stem 3x3, ảnh 32x32, 100 epoch (paper: ResNet34 chuẩn, 224x224, 1000 epoch). Đây
  nhiều khả năng là nguyên nhân chính khiến số tuyệt đối thấp hơn paper 31-54%. Một lần chạy sơ bộ 30 epoch cho NMI
  CIFAR-10 0.398 (so với 0.458 ở 100 epoch).
* Không dùng `hue` trong ColorJitter, không dùng GaussianBlur cho ảnh nhỏ; augmentation cài trên GPU.
* Hai view được ghép thành một batch 2N khi forward (BatchNorm dùng chung thống kê).
* Mẫu số Eq. 2 loại cặp tự thân (khớp "2N-2 negative" trong văn bản của paper).
* Số hạng entropy ở Eq. 6: paper viết `-H(Y)` với `H = sum p log p` (tức entropy âm); đọc đúng mặt chữ sẽ *giảm*
  entropy, trái với mục đích chống sụp đổ. Nhóm dùng dấu *tối đa hoá entropy* (`cluster_entropy_reg` trong `src/model.py`).
* Chỉ 1 seed cho mỗi cấu hình nên chưa có độ lệch chuẩn; chênh lệch cỡ 0.01-0.02 trong ablation chưa đủ để kết luận.
* Chưa chạy ablation độ sâu backbone (Table 5 của paper) và các dataset STL-10 / ImageNet-10 / ImageNet-Dogs / Tiny-ImageNet.