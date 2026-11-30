# Thiết kế: 4 mạng CNN tự xây, train từ đầu

Ngày: 2026-11-30 · Trạng thái: đã duyệt (2026-11-30)

## Vì sao làm

Thầy không cho dùng model có sẵn để fine-tune. Phần chính của đề tài đổi thành **các mạng do nhóm tự thiết kế và train từ đầu**. Accuracy không cần cao. Yêu cầu là với mỗi mạng, nhóm trả lời được:

- vì sao chọn chừng đó lớp;
- vì sao chọn số kênh, kernel, stride;
- vì sao chọn activation, normalization, pooling;
- vì sao chọn optimizer, learning rate, loss, augmentation.

## Mục tiêu

- **3–4 mạng**, xếp thành một bậc thang. Mỗi mạng sửa đúng một điểm yếu mà mạng trước để lộ ra, nên chênh lệch kết quả giữa hai mạng liền nhau được giải thích bằng đúng một yếu tố.
- **Mọi mạng tự viết** bằng các lớp cơ bản của PyTorch: `nn.Conv2d`, `nn.BatchNorm2d`, `nn.ReLU`, `nn.MaxPool2d`, `nn.AdaptiveAvgPool2d`, `nn.Linear`, `nn.Dropout`.
- **Mỗi mạng có một bảng lý do.** Mỗi quyết định có kèm bằng chứng: một con số từ run, một phép tính (tham số, MACs, vùng nhìn), hoặc trích nguồn ý tưởng.
- Có đủ train/val curve, confusion matrix và macro-F1 cho mọi mạng, dùng lại pipeline đánh giá hiện có.

## Không làm

- Không dùng `torchvision.models` hay `timm`, kể cả khi `weights=None`.
- Không dùng trọng số pretrained ở bất kỳ đâu.
- Không đuổi theo accuracy, ví dụ chỉnh thông số vô tội vạ hay ensemble.
- Không thêm dữ liệu và không đổi split. Vẫn dùng 17.407 / 3.733 / 3.746 ảnh, seed 42.

## Thất bại dù code chạy được

- Có mạng mà nhóm không nói được vì sao nó tồn tại, hoặc nó khác mạng trước nhiều hơn một yếu tố.
- Có con số trên slide không lấy từ run hay từ phép tính.
- Đặt tên khiến người nghe hiểu là dùng model có sẵn. Không đặt "ResNet" hay "MobileNet" làm tên mạng; chỉ ghi "ý tưởng từ He et al. 2015", "ý tưởng từ Howard et al. 2017".

## Ràng buộc

- Chỉ làm trong `colab/`. Không sửa `src/`, `app.py`, `README.md`, `outputs/`, `tests/`, `models/best_model.pt`.
- **Bạn là người chạy notebook.** Mình chỉ sửa code, viết cell và chạy pytest.
- Quy trình giữ như cũ: sửa code → bạn chạy → xem kết quả → ổn thì push lên main.
- **Mọi run chạy trên máy local (Mac M4 Pro, `mps`).** Bạn tự mở và chạy notebook. Mình không chạy notebook hay train.
- Hạn nộp còn xa, nên chạy đủ M1–M4 và cả 3 ablation.

## Các cách đã cân nhắc

1. **Bậc thang, mỗi mạng sửa một điểm yếu.** *Đã chọn.* So sánh sạch nhất và câu chuyện tự liền mạch. Nếu dừng ở M3 vẫn đủ ý nghĩa. Đổi lại, các mạng phải làm theo thứ tự.
2. **3–4 kiểu mạng độc lập**, mỗi mạng chỉnh thông số riêng. Đa dạng, nhưng các mạng khác nhau nhiều yếu tố một lúc, nên không trả lời chắc được câu "vì sao mạng này hơn".
3. **Một kiến trúc, thử kỹ thông số.** Trả lời sâu câu "tại sao" nhưng chỉ có 1 mạng. Lấy một phần ý của cách này cho ablation tuỳ chọn bên dưới.

## Bậc thang

Các số dưới đây được đo trên bản nháp bằng `FlopCounterMode`, ảnh 1×3×224×224. Builder đo lại trên code thật.

| Mạng | Thay đổi so với mạng trước | Tham số | MACs | Vùng nhìn | Câu hỏi trả lời |
|---|---|---|---|---|---|
| **M1 · CNN cơ bản** (E1, `src/cnn_baseline.py`) | — | 397.086 | 0,74 G | 38 px | Mốc. E1 cho thấy underfit: train 57,5% < val 61,2%, accuracy vẫn tăng ở epoch 15 |
| **M2 · CNN sâu** | 5 stage × 2 conv 3×3. Kênh 32-64-128-256-512. MaxPool sau 4 stage đầu | ≈ 4,73 M | ≈ 3,28 G | 140 px | Thêm độ sâu và độ rộng thì có hết underfit không? |
| **M3 · CNN sâu + skip** | M2, mỗi stage thành 1 khối residual có 2 conv. Dùng conv 1×1 ở nhánh skip khi số kênh đổi | ≈ 4,91 M | ≈ 3,39 G | 140 px | Cùng độ sâu, skip connection giúp hội tụ nhanh hơn hay tốt hơn bao nhiêu? |
| **M4 · CNN nhẹ** | M3, mỗi conv 3×3 đổi thành depthwise 3×3 + pointwise 1×1. Conv đầu tiên giữ nguyên vì chỉ có 3 kênh | ≈ 0,74 M | ≈ 0,55 G | 140 px | Giảm khoảng 6,7 lần tham số thì mất bao nhiêu accuracy? |

Các phần giống nhau ở M2–M4:

- Conv dùng `bias=False` vì BatchNorm đứng ngay sau đã có shift.
- Thứ tự là Conv → BN → ReLU.
- Head là Global avg pool → Dropout 0,3 → Linear(512 → 30).

Lý do cho từng con số chính (phần này đưa vào bảng lý do, kèm số đo thật):

- **Vì sao 5 stage.** Mỗi lần MaxPool chia đôi kích thước: 224 → 112 → 56 → 28 → 14. Sau 4 lần pool, stage 5 chạy trên lưới 14×14, và vùng nhìn đạt 140 px, đủ phủ phần lớn đĩa thức ăn. Pool thêm một lần (xuống 7×7) thì vùng nhìn rộng hơn nhưng MACs tăng thêm.
- **Vì sao 2 conv 3×3 mỗi stage.** Hai conv 3×3 nhìn được vùng 5×5, giống một conv 5×5. Nhưng chúng tốn 18·C² tham số thay vì 25·C², và có thêm một ReLU nên thêm phi tuyến (ý tưởng từ Simonyan & Zisserman 2014).
- **Vì sao số kênh nhân đôi mỗi stage.** Mỗi khi kích thước không gian giảm 4 lần, nhân đôi số kênh giữ cho lượng tính toán mỗi stage gần như không đổi. Mạng có thêm chỗ chứa đặc trưng ở các tầng trừu tượng hơn.
- **Vì sao ReLU.** Rẻ, không bão hoà ở phía dương nên gradient không bị tắt dần. Có thể so với GELU trong ablation A3.
- **Vì sao BatchNorm.** Chuẩn hoá đầu ra mỗi lớp, nhờ đó train được với lr 1e-3 mà không bị phân kỳ. Kiểm chứng bằng ablation A1.
- **Vì sao Global avg pool thay vì flatten.** Flatten 512×14×14 cần Linear 100.352 → 30, khoảng 3 triệu tham số chỉ riêng lớp cuối, dễ overfit. GAP không có tham số.
- **Vì sao Dropout 0,3 thay vì 0,4 như E1.** Mạng mới chưa overfit thì không cần regularize mạnh. Builder chốt số này sau khi xem train/val curve của M2.

## Công thức train chung

M1–M4 dùng **cùng một công thức**, nên chỉ có kiến trúc thay đổi. **Chạy lại M1** với công thức này (run mới `M1_cnn_basic`). E1 cũ được giữ làm bằng chứng underfit ở 15 epoch.

| Thông số | Giá trị | Lý do |
|---|---|---|
| Optimizer | AdamW, weight decay 1e-4 | Như E1. Adam tự điều chỉnh bước học cho từng tham số nên ít phải dò lr. Weight decay tách riêng khỏi gradient |
| Learning rate | 1e-3 | Như E1. Đây là mặc định của Adam khi train từ đầu, cao hơn 3e-4 vì không có trọng số tốt nào cần giữ |
| Scheduler | ReduceLROnPlateau theo val accuracy, factor 0,5, patience 1 | Như E1. Chỉ giảm lr khi val ngừng tăng |
| Loss | Cross-entropy, label smoothing 0,05 | Như E1 |
| Batch size | 32 | Như E1, vừa VRAM của T4 |
| Epoch | tối đa **30**, early stopping patience **6** | E1 vẫn đang tăng ở epoch 15. Patience 6 vì với ReduceLROnPlateau, val có thể chững 2–3 epoch rồi mới tăng lại sau khi lr giảm |
| Augmentation, normalize, ảnh 224 | Giữ nguyên `train_transform` / `eval_transform` | Không đổi dữ liệu giữa các mạng |
| Seed | 42 | Như mọi run cũ |

## Ablation

Chạy cả 3. Mỗi ablation là 1 run, làm trên mạng tốt nhất trong M2–M4 và chỉ đổi đúng một yếu tố.

- **A1 · Bỏ BatchNorm:** trả lời câu "BN để làm gì?".
- **A2 · SGD momentum 0,9, lr 0,0125 (quy tắc scale tuyến tính: 0,1 × 32/256):** trả lời câu "vì sao AdamW?".
- **A3 · GELU thay ReLU:** trả lời câu "vì sao ReLU?".

## Code

Tất cả nằm trong `colab/`:

- **Module mới `colab/scratch_models.py`:**
  - khối `ConvBNReLU`, `ResidualBlock`, `DepthwiseSeparableConv`;
  - các mạng `DeepCNN` (M2), `ResidualCNN` (M3), `LightCNN` (M4);
  - cờ cho ablation (`use_bn`, `activation`).
- **`colab/models_zoo.build`:** thêm các tên `cnn_deep`, `cnn_res`, `cnn_light`. Các tên này giống `cnn` ở chỗ không nhận `pretrained` hay `freeze_backbone`.
- **`colab/experiments.py`:**
  - thêm các run M1–M4 và A1–A3;
  - thêm trường `epochs`/`patience` theo công thức trên, thêm `optimizer` cho A2;
  - `train_arch.py` dùng ReduceLROnPlateau cho mọi arch train từ đầu.
- **Test (`colab/tests/`):**
  - mỗi mạng trả về đúng shape (B, 30);
  - số tham số khớp đúng con số trong bảng;
  - không import `torchvision.models`;
  - vùng nhìn tính bằng code khớp với bảng.
- **Notebook `01_experiments`:** thêm cell cho mỗi run. Bạn chạy, mình không chạy.
- **Bảng lý do:** sinh từ `slide_assets`, gồm bảng từng layer, tham số, MACs, vùng nhìn. Phần chữ viết tay trong `colab/docs/scratch-models-rationale.md`. Đây là nguồn cho slide và cho phần hỏi đáp.

## Thời gian chạy

- Mọi run chạy trên **Mac M4**, cùng một phần cứng, nên so được cả accuracy lẫn tốc độ.
- Trước run đầu tiên, bạn chạy cell **Chạy thử tốc độ** cho M2 để biết mỗi run mất bao lâu.
- Nếu một run quá chậm, builder có thể thêm một bản cache ảnh đã thu nhỏ cạnh ngắn về 256 px trong `data/`. Transform không đổi; chỉ bỏ được bước giải nén ảnh gốc to.

## Sau khi có kết quả (làm ở vòng sau, không thuộc thiết kế này)

- Viết lại slide:
  - **bỏ hẳn mọi nội dung pretrained và fine-tune** (E2–E4, C1, T*), kể cả một dòng nhắc tới. Câu chuyện chỉ còn các mạng tự xây;
  - thêm một slide cho mỗi mạng (sơ đồ, bảng tham số) và slide so sánh bậc thang.
  - File kết quả cũ được giữ nguyên, không xoá.
- Đổi checkpoint demo sang mạng tự xây tốt nhất.

## Để builder tự quyết

- Vị trí chính xác của Dropout.
- Cách tính vùng nhìn khi có nhánh skip (lấy theo nhánh dài nhất).
- Tên file của run.
- Có cần cache ảnh hay không, sau khi đo tốc độ.
