# Lý do thiết kế: các mạng CNN tự xây M1–M4

Tài liệu này là nguồn cho slide và cho phần hỏi đáp. Mỗi quyết định có kèm bằng chứng: một phép tính, một con số đo từ code, hoặc nguồn của ý tưởng. Kết quả train được điền sau khi chạy notebook `04_scratch`.

- **Code:** `colab/scratch_models.py` (M2–M4), `src/cnn_baseline.py` (M1).
- **Thiết kế:** `colab/docs/2026-11-30-scratch-models-design.md`.
- **Nguồn các con số:** `colab.tools.slide_assets.model_summary`, đo với ảnh 1×3×224×224.

## Tổng quan bậc thang

Mỗi mạng sửa đúng một điểm yếu của mạng trước, nên chênh lệch kết quả giữa hai mạng liền nhau được giải thích bằng đúng một yếu tố.

| Mạng | Khác mạng trước | Tham số | MACs | Vùng nhìn | Câu hỏi |
|---|---|---|---|---|---|
| M1 · CNN cơ bản | — | 397.086 | 0,74 G | 38 px | Mốc. E1 (15 epoch) underfit: train 57,5% < val 61,2% |
| M2 · CNN sâu | 5 stage × 2 conv, kênh 32→512 | 4.729.598 | 3,28 G | 140 px | Sâu và rộng hơn thì có hết underfit không? |
| M3 · CNN sâu + skip | thêm skip connection quanh mỗi stage | 4.905.758 | 3,39 G | 140 px | Cùng độ sâu, skip giúp bao nhiêu? |
| M4 · CNN nhẹ | conv 3×3 → depthwise 3×3 + pointwise 1×1 | 735.838 | 0,55 G | 140 px | Ít hơn 6,7 lần tham số thì mất bao nhiêu? |

**Vùng nhìn** là số pixel của ảnh gốc mà một điểm ở feature map cuối "nhìn thấy". Công thức đi lần lượt qua từng lớp, bắt đầu với r = 1, j = 1:

- r += (k − 1) · j;
- j *= stride.

Kết quả:

| Mạng | Các bước | Vùng nhìn |
|---|---|---|
| M1 | 3 → 4 → 8 → 10 → 18 → 22 → 38 | 38 px |
| M2 | mỗi stage có 2 conv 3×3, mỗi conv cộng thêm 2·j; MaxPool cộng thêm j rồi nhân j cho 2 | 140 px |

## M1 · CNN cơ bản (mốc)

| Quyết định | Giá trị | Lý do và bằng chứng |
|---|---|---|
| Số block | 4 × (Conv 3×3 → BN → ReLU → MaxPool) | Thiết kế ban đầu của nhóm, đủ nhỏ để train nhanh |
| Kênh | 32-64-128-256 | Nhân đôi sau mỗi lần pool (giải thích ở M2) |
| Head | GAP → Dropout 0,4 → Linear(256 → 30) | 7.710 tham số |
| Điểm yếu | Vùng nhìn 38 px trên ảnh 224 px; chỉ 0,4 M tham số | E1 underfit: train 57,5% < val 61,2%, accuracy vẫn tăng ở epoch 15 |

## M2 · CNN sâu

| Quyết định | Giá trị | Lý do và bằng chứng |
|---|---|---|
| Số stage | 5 | Mỗi MaxPool 2×2 chia đôi kích thước: 224 → 112 → 56 → 28 → 14. Sau 4 lần pool, stage 5 chạy trên lưới 14×14 và vùng nhìn đạt **140 px**, gấp 3,7 lần M1. Pool thêm một lần xuống 7×7 thì vùng nhìn rộng hơn nhưng mất chi tiết không gian |
| Conv mỗi stage | 2 conv 3×3 | 2 conv 3×3 nhìn được vùng 5×5, giống một conv 5×5. Nhưng chúng tốn 18·C² tham số thay vì 25·C² (ít hơn 28%), và có thêm một ReLU nên thêm phi tuyến (ý tưởng từ Simonyan & Zisserman 2014) |
| Kernel | 3×3, padding 1 | Nhỏ nhất mà vẫn nhìn được hàng xóm theo cả hai chiều. Padding 1 giữ nguyên kích thước, chỉ pool mới thu nhỏ |
| Kênh | 32-64-128-256-512 | Mỗi stage kích thước không gian giảm 4 lần và số kênh tăng 2 lần, nên lượng tính toán không dồn hết vào các tầng đầu. Các tầng sâu có nhiều kênh hơn để chứa đặc trưng trừu tượng hơn |
| Pooling | MaxPool 2×2 sau stage 1–4 | Giữ đặc trưng mạnh nhất trong mỗi ô 2×2, không có tham số |
| Normalization | BatchNorm sau mỗi conv | Chuẩn hoá đầu ra mỗi lớp về trung bình 0, phương sai 1 theo batch, nhờ đó train ổn định với lr 1e-3. Kiểm chứng bằng **A1** |
| Bias của conv | Không có (`bias=False`) | BatchNorm đứng ngay sau đã có tham số shift β, nên bias của conv là thừa. A1 bỏ BN thì bật lại bias |
| Activation | ReLU | Rẻ, đạo hàm bằng 1 ở phía dương nên gradient không bị tắt dần qua 10 lớp. Kiểm chứng bằng **A3** (GELU) |
| Head | GAP → Dropout 0,3 → Linear(512 → 30) | 15.390 tham số. Nếu dùng flatten 512×14×14 thì cần Linear 100.352 → 30, khoảng 3 triệu tham số chỉ riêng lớp cuối, dễ overfit |
| Dropout | 0,3 (M1 là 0,4) | Mạng đang underfit thì không cần regularize mạnh. Giữ cố định cho M2–M4 để so sánh công bằng |
| Tham số | 4.729.598 | 75% nằm ở stage 5 (3.540.992), vì tham số của conv tỉ lệ với kênh vào × kênh ra |
| Số lớp có trọng số | 10 conv + 1 Linear = 11 | |

## M3 · CNN sâu + skip connection

| Quyết định | Giá trị | Lý do và bằng chứng |
|---|---|---|
| Khối | conv 3×3 → BN → ReLU → conv 3×3 → BN, cộng skip, rồi ReLU | Các conv giữ y như M2, chỉ thêm đường tắt, nên chênh lệch M3 − M2 là tác dụng của skip (ý tưởng từ He et al. 2015) |
| Skip | Identity nếu số kênh không đổi; Conv 1×1 + BN nếu kênh đổi | Phép cộng cần hai tensor cùng shape. Ở mạng này mỗi stage đều đổi kênh, nên cả 5 stage dùng conv 1×1, thêm 176.160 tham số (+3,7%) |
| Vì sao skip giúp | Gradient có đường đi thẳng qua phép cộng | Đạo hàm của y = F(x) + x theo x là ∂F/∂x + 1, nên gradient không bị nhân nhỏ dần qua các lớp. Mạng chỉ cần học phần chênh lệch F(x) |
| ReLU sau phép cộng | | Nếu đặt ReLU trước phép cộng, nhánh body chỉ cộng thêm được số dương |
| Tham số | 4.905.758 | |
| Vùng nhìn | 140 px | Tính theo nhánh dài nhất (nhánh body). Conv 1×1 ở nhánh skip không mở rộng vùng nhìn |

## M4 · CNN nhẹ (depthwise separable)

| Quyết định | Giá trị | Lý do và bằng chứng |
|---|---|---|
| Conv 3×3 | depthwise 3×3 (`groups = C_in`) → BN → ReLU → pointwise 1×1 (C_in → C_out) → BN | Tách conv thường làm hai việc: lọc không gian riêng từng kênh, rồi trộn các kênh. Tham số giảm từ 9·C_in·C_out xuống 9·C_in + C_in·C_out. Với C = 512, conv thường tốn 2.359.296 tham số, bản tách chỉ tốn 266.752, ít hơn **8,8 lần** (ý tưởng từ Howard et al. 2017) |
| Conv đầu tiên | Conv 3×3 thường (3 → 32) | Ảnh chỉ có 3 kênh, tách ra thì gần như không tiết kiệm được gì |
| Skip | Giữ như M3 | Chỉ đổi đúng một yếu tố so với M3 |
| Tham số | 735.838 (ít hơn M3 6,7 lần) | |
| MACs | 0,55 G (ít hơn M3 6,2 lần) | |

## Công thức train (giống nhau cho M1–M4)

| Thông số | Giá trị | Lý do |
|---|---|---|
| Optimizer | AdamW, weight decay 1e-4 | Adam tự điều chỉnh bước học cho từng tham số theo độ lớn gradient gần đây, nên ít phải dò lr. Phiên bản W tách weight decay khỏi gradient. Kiểm chứng bằng **A2** |
| Learning rate | 1e-3 | Giá trị mặc định của Adam. Train từ đầu nên không có trọng số tốt nào cần giữ |
| Scheduler | ReduceLROnPlateau theo val accuracy, factor 0,5, patience 1 | Chỉ giảm lr khi val ngừng tăng 2 epoch liên tiếp. Không cần biết trước số epoch |
| Loss | Cross-entropy, label smoothing 0,05 | Nhãn đúng được 0,95 thay vì 1, nên mạng không bị đẩy tới mức quá tự tin. Một số ảnh trong dữ liệu có thể bị gán nhãn sai |
| Batch size | 32 | Vừa bộ nhớ GPU. BatchNorm vẫn có đủ mẫu để ước lượng thống kê |
| Epoch | tối đa 30, early stopping patience 6 | E1 vẫn đang tăng ở epoch 15. Patience 6 vì sau mỗi lần giảm lr, val có thể chững 2–3 epoch rồi mới tăng lại |
| Augmentation | RandomResizedCrop(224, scale 0,7–1), lật ngang, ColorJitter(0,15, 0,15, 0,1) | Món ăn không đổi khi lật hay cắt bớt viền. Màu chỉ đổi nhẹ, vì màu là đặc trưng quan trọng của món (nước dùng, rau) |
| Chuẩn hoá ảnh | mean/std của ImageNet | Đưa các kênh về cùng thang đo, nhờ đó gradient của lớp đầu cân bằng giữa các kênh màu |
| Seed | 42 | Như mọi run khác |
| Phần cứng | Mac M4 (`mps`, fp32) cho mọi run | Để so sánh được cả accuracy lẫn tốc độ |

## Ablation (trên mạng có val cao nhất trong M2–M4)

| Run | Thay đổi | Câu hỏi |
|---|---|---|
| A1 | Bỏ BatchNorm (conv có bias) | BatchNorm để làm gì? |
| A2 | SGD momentum 0,9, lr 0,0125 | Vì sao chọn AdamW? lr lấy theo quy tắc scale tuyến tính: 0,1 × 32 / 256 = 0,0125 |
| A3 | GELU thay ReLU | Vì sao chọn ReLU? |

## Kết quả

Số lấy từ `colab/results/_scratch/comparison.csv` và `history.csv` của từng run. Mọi run chạy trên Mac M4, seed 42, tối đa 30 epoch.

| Run | Val | Test | Macro-F1 | Train − val (epoch tốt nhất) | Epoch đầu tiên val ≥ 70% | Epoch tốt nhất |
|---|---|---|---|---|---|---|
| M1 · CNN cơ bản | 68,2% | 69,4% | 0,687 | −2,7 | không đạt | 28 |
| M2 · CNN sâu | 79,3% | 78,8% | 0,783 | +9,3 | 19 | 30 |
| **M3 · CNN sâu + skip** | **82,3%** | **81,3%** | **0,810** | +10,0 | 10 | 28 |
| M4 · CNN nhẹ | 79,4% | 79,4% | 0,792 | +15,0 | 9 | 28 |
| A1 · M3 bỏ BN | 66,5% | 66,0% | 0,654 | +20,9 | không đạt | 28 |
| A2 · M3 dùng SGD | 81,7% | 81,2% | 0,806 | +7,3 | 13 | 29 |
| A3 · M3 dùng GELU | 82,6% | 82,1% | 0,817 | +11,4 | 11 | 28 |

Đọc kết quả:

- **M1 → M2, +11,1 điểm val.** Đây là bước tăng lớn nhất. M1 vẫn underfit (train thấp hơn val), còn M2 đã có train cao hơn val 9 điểm, nghĩa là mạng đã đủ sức chứa. M2 đạt tốt nhất ở epoch 30 và lr mới giảm 2 lần, nên có thể chưa hội tụ hẳn.
- **M2 → M3, skip connection: hội tụ nhanh gấp đôi.** Val đạt 70% ở epoch 10 thay vì 19, kết quả cuối +2,9 điểm. Một phần của 2,9 điểm có thể do M2 chưa train xong, nên kết luận chắc chắn là về tốc độ hội tụ.
- **M3 → M4, ít hơn 6,7 lần tham số: −2,9 điểm**, ngang với M2.
  - MACs ít hơn 6,2 lần, nhưng tốc độ suy luận trên GPU M4 chỉ nhanh hơn khoảng 1,3 lần (546 so với 414 ảnh/giây), vì depthwise conv không tận dụng GPU tốt.
  - M4 còn có thêm BN + ReLU giữa conv depthwise và pointwise. Đây là thiết kế chuẩn, nhưng là khác biệt thứ hai so với M3.
- **A1, bỏ BatchNorm: −15,8 điểm.** Yếu tố quan trọng nhất. Train − val tăng lên +21 điểm, tức là tổng quát hoá cũng kém đi.
- **A2 (SGD, −0,5) và A3 (GELU, +0,3) nằm trong sai số.**
  - Với 3.746 ảnh test và accuracy khoảng 0,8, khoảng tin cậy 95% là ±1,96·√(0,8·0,2/3.746) ≈ ±1,3 điểm. Mỗi cấu hình chỉ chạy 1 seed.
  - AdamW được giữ vì không phải dò lr, chứ không phải vì accuracy cao hơn.
  - ReLU được giữ vì đơn giản hơn GELU và cho kết quả ngang.
- **Mô hình cuối: M3.** Nhóm chọn M3, mạng của bậc thang thiết kế. A3 có val cao hơn 0,3 điểm, nằm trong sai số.
- **Lớp yếu nhất ở mọi mạng:** bánh canh (F1 0,61 ở M3), bánh chưng, hủ tiếu. Lớp tốt nhất: bún đậu mắm tôm (0,96), bánh mì (0,94).
- **M1L** (M1 với giới hạn 60 epoch, early stopping vẫn bật) trả lời câu "train thêm thì M1 lên được bao nhiêu". M1L tự dừng ở epoch 45 (lr đã giảm còn khoảng 4·10⁻⁶). Val tốt nhất 69,6% ở epoch 39, test 70,0%, macro-F1 0,694: chỉ hơn M1 1,4 điểm val và 0,6 điểm test. Train vẫn thấp hơn val (67,0% so với 69,6%), nên M1 thiếu sức chứa chứ không thiếu epoch. 30 epoch đầu của M1L trùng khớp M1, vì cùng seed và cùng máy.
