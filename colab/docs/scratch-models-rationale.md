# Lý do thiết kế: các mạng CNN tự xây M1, M2

Tài liệu này là nguồn cho slide và cho phần hỏi đáp. Mỗi quyết định có kèm bằng chứng: một phép tính, một con số đo từ code, hoặc nguồn của ý tưởng. Kết quả train được điền sau khi chạy notebook `04_scratch`.

- **Code:** `colab/scratch_models.py` (M2), `src/cnn_baseline.py` (M1).
- **Thiết kế:** `colab/docs/2026-11-30-scratch-models-design.md`.
- **Nguồn các con số:** `colab.tools.slide_assets.model_summary`, đo với ảnh 1×3×224×224.

## Tổng quan

Nhóm chốt 2 mạng. M2 sửa đúng điểm yếu của M1, nên chênh lệch kết quả được giải thích bằng đúng một yếu tố (kiến trúc). Mỗi mạng có thêm một bản L (M1L, M2L) chỉ nâng giới hạn epoch từ 30 lên 60.

| Mạng | Khác mạng trước | Tham số | MACs | Vùng nhìn | Câu hỏi |
|---|---|---|---|---|---|
| M1 · CNN cơ bản | — | 397.086 | 0,74 G | 38 px | Mốc. E1 (15 epoch) underfit: train 57,5% < val 61,2% |
| M2 · CNN sâu | 5 stage × 2 conv, kênh 32→512 | 4.729.598 | 3,28 G | 140 px | Sâu và rộng hơn thì có hết underfit không? |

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
| Normalization | BatchNorm sau mỗi conv | Chuẩn hoá đầu ra mỗi lớp về trung bình 0, phương sai 1 theo batch, nhờ đó train ổn định với lr 1e-3. |
| Bias của conv | Không có (`bias=False`) | BatchNorm đứng ngay sau đã có tham số shift β, nên bias của conv là thừa. |
| Activation | ReLU | Rẻ, đạo hàm bằng 1 ở phía dương nên gradient không bị tắt dần qua 10 lớp. |
| Head | GAP → Dropout 0,3 → Linear(512 → 30) | 15.390 tham số. Nếu dùng flatten 512×14×14 thì cần Linear 100.352 → 30, khoảng 3 triệu tham số chỉ riêng lớp cuối, dễ overfit |
| Dropout | 0,3 (M1 là 0,4) | Mạng đang underfit thì không cần regularize mạnh. Giữ cố định cho M2 và M2L |
| Tham số | 4.729.598 | 75% nằm ở stage 5 (3.540.992), vì tham số của conv tỉ lệ với kênh vào × kênh ra |
| Số lớp có trọng số | 10 conv + 1 Linear = 11 | |

## Công thức train (giống nhau cho M1 và M2)

| Thông số | Giá trị | Lý do |
|---|---|---|
| Optimizer | AdamW, weight decay 1e-4 | Adam tự điều chỉnh bước học cho từng tham số theo độ lớn gradient gần đây, nên ít phải dò lr. Phiên bản W tách weight decay khỏi gradient. |
| Learning rate | 1e-3 | Giá trị mặc định của Adam. Train từ đầu nên không có trọng số tốt nào cần giữ |
| Scheduler | ReduceLROnPlateau theo val accuracy, factor 0,5, patience 1 | Chỉ giảm lr khi val ngừng tăng 2 epoch liên tiếp. Không cần biết trước số epoch |
| Loss | Cross-entropy, label smoothing 0,05 | Nhãn đúng được 0,95 thay vì 1, nên mạng không bị đẩy tới mức quá tự tin. Một số ảnh trong dữ liệu có thể bị gán nhãn sai |
| Batch size | 32 | Vừa bộ nhớ GPU. BatchNorm vẫn có đủ mẫu để ước lượng thống kê |
| Epoch | tối đa 30 (M1L, M2L: 60), early stopping patience 6 | E1 vẫn đang tăng ở epoch 15. Patience 6 vì sau mỗi lần giảm lr, val có thể chững 2–3 epoch rồi mới tăng lại |
| Augmentation | RandomResizedCrop(224, scale 0,7–1), lật ngang, ColorJitter(0,15, 0,15, 0,1) | Món ăn không đổi khi lật hay cắt bớt viền. Màu chỉ đổi nhẹ, vì màu là đặc trưng quan trọng của món (nước dùng, rau) |
| Chuẩn hoá ảnh | mean/std của ImageNet | Đưa các kênh về cùng thang đo, nhờ đó gradient của lớp đầu cân bằng giữa các kênh màu |
| Seed | 42 | Như mọi run khác |
| Phần cứng | Mac M4 (`mps`, fp32) cho mọi run | Để so sánh được cả accuracy lẫn tốc độ |

## Kết quả

Số lấy từ `colab/results/_scratch/comparison.csv` và `history.csv` của từng run. Mọi run chạy trên Mac M4, seed 42.

| Run | Epoch tối đa | Val | Test | Macro-F1 | Train − val (epoch tốt nhất) | Epoch đầu tiên val ≥ 70% | Epoch tốt nhất | Đã chạy |
|---|---|---|---|---|---|---|---|---|
| M1 · CNN cơ bản | 30 | 68,2% | 69,4% | 0,687 | −2,7 | không đạt | 28 | 30 |
| M1L | 60 | 69,6% | 70,0% | 0,694 | −2,6 | không đạt | 39 | 45 |
| M2 · CNN sâu | 30 | 79,3% | 78,8% | 0,783 | +9,3 | 19 | 30 | 30 |
| **M2L** | 60 | **80,4%** | **80,1%** | **0,801** | +13,8 | 19 | 45 | 51 |

Đọc kết quả:

- **M1 → M2, +11,2 điểm val.** Đây là bước tăng lớn nhất. M1 vẫn underfit (train thấp hơn val), còn M2 có train cao hơn val 9,3 điểm, nghĩa là mạng đã đủ sức chứa. M2 đạt tốt nhất ở epoch 30, đúng epoch cuối, nên chưa hội tụ.
- **M1L** (M1 với giới hạn 60 epoch) trả lời câu "train thêm thì M1 lên được bao nhiêu". M1L tự dừng ở epoch 45. Val tốt nhất 69,6% ở epoch 39: chỉ hơn M1 1,4 điểm val và 0,6 điểm test. Train vẫn thấp hơn val, nên M1 thiếu sức chứa chứ không thiếu epoch. 30 epoch đầu của M1L trùng khớp M1, vì cùng seed và cùng máy.
- **M2L** (M2 với giới hạn 60 epoch) tự dừng ở epoch 51, tốt nhất ở epoch 45 (lr lúc đó còn 3,125·10⁻⁵): +1,0 điểm val, +1,3 điểm test so với M2. M2L đã hội tụ nhưng bắt đầu overfit: train − val tăng từ +9,3 lên +13,8. 27 epoch đầu trùng khớp M2; run bị ngắt và chạy tiếp từ checkpoint epoch 28 nên từ đó số lệch nhẹ.
- **Sai số:** với 3.746 ảnh test và accuracy khoảng 0,8, khoảng tin cậy 95% là ±1,96·√(0,8·0,2/3.746) ≈ ±1,3 điểm. Mỗi cấu hình chỉ chạy 1 seed. M2L hơn M2 1,3 điểm test, ngang sai số, nên chỉ nói "nhỉnh hơn".
- **Mô hình cuối: M2L**, chọn theo val (cao nhất trong 4 run). Thứ tự 4 run trên test giống hệt trên val.
- **Lớp yếu nhất:** bánh canh (F1 0,59 ở M2L), hủ tiếu, bánh đúc, bánh tét, phở, bánh chưng. Lớp tốt nhất: bún đậu mắm tôm (0,93), bánh mì (0,91).
- **Bước tiếp theo nếu có thời gian:** regularize mạnh hơn (augmentation, dropout), vì M2L đã overfit; train lâu hơn nữa không giúp.
