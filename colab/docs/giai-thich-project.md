# Giải thích project theo slide

Tài liệu cho cả nhóm đọc để hiểu và thuyết trình. Thứ tự đi theo slide (`colab/slides/deck.json`). Mỗi khái niệm gồm: **làm gì** → **công thức** → **ví dụ số** → **code**.

Mọi kích thước tensor, số tham số và ví dụ số trong tài liệu đều lấy từ việc chạy code thật (forward 1 ảnh ngẫu nhiên trên CPU), không tự tính tay.

**Tóm tắt trong 30 giây.** Nhóm phân loại ảnh 30 món ăn Việt bằng CNN tự viết, train từ đầu (thầy không cho dùng model có sẵn). Có **2 mạng** và **4 run**:

| Run | Là gì | Val | Test | Macro-F1 |
|---|---|---|---|---|
| M1 | CNN cơ bản 4 stage, tối đa 30 epoch | 68,2% | 69,4% | 0,687 |
| M1L | M1, cho tối đa 60 epoch | 69,6% | 70,0% | 0,694 |
| M2 | CNN sâu 5 stage × 2 conv, tối đa 30 epoch | 79,3% | 78,8% | 0,783 |
| **M2L** | M2, cho tối đa 60 epoch (tự dừng ở epoch 51) | **80,4%** | **80,1%** | **0,801** |

Chữ **L** là *long*: cùng mạng, cùng mọi thông số, chỉ nâng giới hạn epoch từ 30 lên 60. **Mô hình cuối và demo là M2L.** Câu chuyện của slide: M1 underfit → M2 sâu hơn sửa underfit (+11,2 điểm) → M2 chưa hội tụ → M2L train lâu hơn (+1,0 điểm) → M2L bắt đầu overfit.

## Mục lục
0. [Code ở đâu](#0-code-ở-đâu)
1. [Phần 1: Dữ liệu (slide 3–6)](#phần-1-dữ-liệu-slide-36)
2. [Phần 2: M1 và các lớp cơ bản (slide 7–11)](#phần-2-m1-và-các-lớp-cơ-bản-slide-711)
3. [Phần 3: Tinh chỉnh M2 → M2L (slide 12–16)](#phần-3-tinh-chỉnh-m2--m2l-slide-1216)
4. [Phần 4: Kết quả (slide 17–21)](#phần-4-kết-quả-slide-1721)
5. [Phần 5: Kết luận (slide 22–23) và phụ lục (24–26)](#phần-5-kết-luận-slide-2223-và-phụ-lục-2426)

---

## 0. Code ở đâu

| Việc | File |
|---|---|
| Làm sạch dữ liệu, chia train/val/test | [`src/data_cleaning.py`](../../src/data_cleaning.py) |
| Resize, augmentation, chuẩn hoá | [`src/dataset.py:72`](../../src/dataset.py#L72) |
| M1 (`CNNBaseline`) | [`src/cnn_baseline.py:31`](../../src/cnn_baseline.py#L31) |
| M2 (`DeepCNN`) | [`colab/scratch_models.py:56`](../scratch_models.py#L56) |
| Chọn mạng theo tên (`cnn` là M1, `cnn_deep` là M2) | [`colab/models_zoo.py:11`](../models_zoo.py#L11) |
| Thông số train của M1, M2 | [`colab/experiments.py:46`](../experiments.py#L46) |
| Bản L (M1L, M2L): chỉ đổi `epochs=60` | [`colab/experiments.py:53`](../experiments.py#L53) |
| **Vòng lặp train** (loss, backward, AdamW, scheduler, early stopping) | [`colab/train_arch.py:132`](../train_arch.py#L132) |
| Đánh giá trên test (accuracy, F1, confusion matrix) | [`colab/evaluation.py:28`](../evaluation.py#L28) |
| Notebook bấm chạy | [`colab/notebooks/04_scratch.ipynb`](../notebooks/04_scratch.ipynb) |
| Kết quả từng run (history, metrics, hình) | [`colab/results/M2L_cnn_deep_e60/`](../results/M2L_cnn_deep_e60/) … |
| Bảng so sánh 4 run | [`colab/results/_scratch/comparison.csv`](../results/_scratch/comparison.csv) |
| App demo | [`colab/demo_app.py`](../demo_app.py) |

Lệnh train một run (notebook chạy đúng lệnh này, thay `M2L` bằng `M1`, `M1L`, `M2`):

```bash
.venv/bin/python -m colab.train_arch --scratch M2L --runs-dir "<Drive>/DL/vnfood_colab/runs" --manifest "<manifest>"
```

---

## Phần 1: Dữ liệu (slide 3–6)

### Slide 3 · Dataset
- 30 lớp món ăn, nguồn HuggingFace `TuyenTrungLe/vietnamese_food_images`.
- Sau khi làm sạch còn 24.886 ảnh.
- Lớp ít nhất là bánh pía (437 ảnh), lớp nhiều nhất là bún bò Huế (1.517 ảnh), chênh khoảng 3,5 lần.

### Slide 4 · Dataset bị gì?
| Vấn đề | Hậu quả |
|---|---|
| Ảnh trùng nằm ở cả train và test: split gốc có 38 nhóm trùng từng pixel, 21 ảnh test trùng ảnh train | Mạng đã "xem trước đề thi", nên accuracy test bị thổi phồng |
| Ảnh gần trùng (resize, nén lại, chỉnh màu) | So file không bắt được vì byte khác nhau |
| 52 ảnh có bản trùng nằm ở **lớp khác** (ví dụ bánh đúc ↔ bánh giò) | Cùng một đầu vào nhưng có hai đáp án, gradient bị kéo về hai hướng |
| Ảnh hỏng | Đã kiểm tra: 0 ảnh |

### Slide 5 · Làm sạch bằng cách nào?
Quy trình: gộp mọi split gốc (25.136 ảnh) → SHA-256 → dHash + BK-tree → union-find → giữ 1 ảnh mỗi nhóm (loại 250 ảnh) → chia phân tầng 70/15/15.

#### ① SHA-256: bắt ảnh trùng y hệt từng byte
- **Làm gì:** biến nội dung file thành một chuỗi 64 ký tự hex. Hai file giống hệt nhau thì ra cùng chuỗi. Chỉ cần khác 1 byte là chuỗi khác hoàn toàn.
- **Ví dụ:** `Pho/001.jpg` và `Pho/087.jpg` là cùng một file bị tải hai lần → hash giống nhau → hai ảnh vào cùng một nhóm.
- **Hạn chế:** nếu ảnh bị nén lại thì byte thay đổi và hash khác hẳn. Vì vậy cần thêm bước ②.

```python
# src/data_cleaning.py:22
def file_sha256(path):
    digest = hashlib.sha256()
    for chunk in iter(lambda: file.read(1024 * 1024), b""):   # đọc từng 1 MB
        digest.update(chunk)
    return digest.hexdigest()
```

#### ② dHash: "vân tay" 64 bit của ảnh
- **Làm gì:** tóm tắt *hình dáng sáng/tối* của ảnh. Resize, nén hay chỉnh màu nhẹ thì dHash gần như không đổi.
- **Các bước:**
  1. Chuyển ảnh sang ảnh xám.
  2. Resize về **9 cột × 8 hàng**.
  3. Trên mỗi hàng, so 9 pixel kề nhau thành 8 phép so.
  4. Gộp lại được 8 hàng × 8 = **64 bit**.

$$\text{bit}_{y,x} = \begin{cases}1 & \text{nếu } p_{y,x} < p_{y,x+1} \\ 0 & \text{ngược lại}\end{cases}$$

- **Ví dụ:** một hàng xám `[10, 20, 15, 30, 40, 35, 50, 60, 55]` cho các phép so 10<20 → 1, 20<15 → 0, 15<30 → 1… Kết quả là `10110110`.

```python
# src/data_cleaning.py:30
image = image.convert("L").resize((9, 8))                                  # xám, 9×8
value = (value << 1) | int(pixels[y*9 + x] < pixels[y*9 + x + 1])           # nối từng bit
```

#### ③ Khoảng cách Hamming: hai ảnh có "gần trùng" không?
- **Làm gì:** đếm số bit khác nhau giữa hai hash. XOR hai hash rồi đếm số bit 1.

$$d(a,b) = \text{popcount}(a \oplus b)$$

- **Ngưỡng:** $d \le 5$ trên 64 bit thì coi là gần trùng.
- **Ví dụ:** hai hash chỉ khác nhau ở 2 bit (`a ^ b = 0b1001`) → $d = 2 \le 5$ → gần trùng.
- **Code:** `(value ^ node_value).bit_count()` ở [`src/data_cleaning.py:51`](../../src/data_cleaning.py#L51).

#### ④ BK-tree: tìm hash gần nhau mà không phải so mọi cặp
- **Vì sao cần:** 25.136 ảnh thì so mọi cặp là khoảng 316 triệu phép so.
- **Cấu trúc:** mỗi nút là một hash. Mỗi nút con được gắn với cạnh mang nhãn là *khoảng cách tới nút cha*.
- **Mẹo:** Hamming thoả bất đẳng thức tam giác. Khi tìm hash cách $Q$ không quá $t$, nếu $d(Q,\text{nút}) = d$ thì chỉ cần đi vào các nhánh con có nhãn trong khoảng $[d-t,\ d+t]$. Các nhánh còn lại chắc chắn không có kết quả.
- **Ví dụ:** $t = 5$, $d(Q, \text{gốc}) = 20$ → chỉ xét các nhánh 15…25, bỏ qua mọi nhánh khác.

```python
# src/data_cleaning.py:58
distance = (value ^ node_value).bit_count()
for child_distance in range(max(1, distance - threshold), distance + threshold + 1):
    if child_distance in children: matches.extend(children[child_distance].search(value, threshold))
```

#### ⑤ Union-find: gom các cặp trùng thành nhóm
- **Làm gì:** nếu A trùng B và B gần trùng C thì A, B, C là *một nhóm*. Trong mỗi nhóm chỉ giữ ảnh có chỉ số nhỏ nhất.
- **Cách làm:** mảng `union[i]` lưu "cha" của phần tử i. `find` đi ngược lên tới gốc, và `union_sets` nối hai gốc với nhau.
- **Ví dụ:**
  - SHA-256 cho thấy ảnh 0 và ảnh 7 giống nhau → nối 0 với 7.
  - dHash cho thấy ảnh 7 và ảnh 12 gần nhau → nối 7 với 12.
  - Kết quả là nhóm {0, 7, 12}: giữ ảnh 0, loại ảnh 7 và 12.
- **Kết quả thật:** loại 250 ảnh trong 244 nhóm. 198 ảnh trùng cùng nhãn, 52 ảnh trùng khác nhãn.

```python
# src/data_cleaning.py:93 (find), :143 (giữ ảnh nhỏ nhất)
while union[index] != index: union[index] = union[union[index]]; index = union[index]
retained = min(indices)
```

#### ⑥ Chia phân tầng 70/15/15 (stratified), seed 42
- **Làm gì:** chia **riêng từng lớp**, nên lớp nào cũng giữ đúng tỉ lệ trong cả 3 tập. Tách 30% ra trước, rồi chia đôi phần đó thành val và test.
- **Ví dụ:** bánh pía có 437 ảnh → train 305, giữ lại 132, chia đôi thành val 66 và test 66.
- **Kết quả:** train 17.407, val 3.733, test 3.746. Mọi mạng dùng **cùng một file split**.
- **Vì sao lọc trùng rồi mới chia:** nếu chia trước, hai bản của cùng một ảnh vẫn có thể rơi vào train và test.

```python
# src/data_cleaning.py:184
train, held_out = train_test_split(class_indices, test_size=0.30, random_state=42)
val, test       = train_test_split(held_out,      test_size=0.50, random_state=42)
```

### Slide 6 · Tiền xử lý: ảnh thành tensor `3×224×224`

**Tensor `3×224×224` là gì?** Ảnh là một khối số có kích thước **kênh × cao × rộng**:
- **3** là 3 kênh màu R (đỏ), G (lục), B (lam).
- **224 × 224** là số pixel theo chiều cao × chiều rộng.
- Tổng cộng 3·224·224 = 150.528 con số cho một ảnh.

Khi train, mạng nhận một lô (batch) 32 ảnh, tức là tensor `32×3×224×224`. Các bảng bên dưới ghi kích thước cho **1 ảnh** và bỏ chiều 32.

| Bước | Train | Val/Test |
|---|---|---|
| Đưa về 224 | `RandomResizedCrop(224, scale=(0.7,1.0))`: cắt ngẫu nhiên 70–100% diện tích rồi resize | `Resize(256)` rồi `CenterCrop(224)` |
| Augmentation | `RandomHorizontalFlip` (lật ngang, xác suất 0,5), `ColorJitter(0.15, 0.15, 0.1)` | không có, để kết quả lặp lại được |
| `ToTensor` | pixel 0–255 → số thực 0–1 | như train |
| `Normalize` | $x' = (x-\mu)/\sigma$ cho từng kênh | như train |

- **Normalize để làm gì:** đưa mỗi kênh về quanh 0 với độ lệch cỡ 1, để 3 kênh có thang đo như nhau và gradient ổn định.
- **Các hằng số:** $\mu = (0{,}485;\ 0{,}456;\ 0{,}406)$, $\sigma = (0{,}229;\ 0{,}224;\ 0{,}225)$.
- **Ví dụ:** pixel đỏ R = 200 → 200/255 = 0,784 → (0,784 − 0,485)/0,229 = **1,307**.

```python
# src/dataset.py:72
transforms.RandomResizedCrop(224, scale=(0.7, 1.0)), transforms.RandomHorizontalFlip(),
transforms.ColorJitter(0.15, 0.15, 0.1), transforms.ToTensor(), transforms.Normalize(MEAN, STD)
```

---

## Phần 2: M1 và các lớp cơ bản (slide 7–11)

### Slide 7 · Phương pháp: M1 → M2
Bắt đầu từ M1, đọc kết quả để biết nó yếu ở đâu, rồi sửa bằng M2. Mỗi bước chỉ đổi **một** yếu tố: cùng dữ liệu, cùng công thức train (slide 9), cùng seed, cùng máy.

| Run | Thay đổi so với run trước | Để làm gì |
|---|---|---|
| M1 | 4 stage Conv–BN–ReLU–MaxPool | Mốc ban đầu |
| M2 | 2 conv mỗi stage, thêm stage 5, số kênh tới 512 | Sửa underfit của M1 (thiếu sức chứa) |
| M1L, M2L | Cùng mạng, chỉ nâng giới hạn epoch 30 → 60 | Trả lời câu "train thêm thì sao"; early stopping tự dừng |

### Slide 8 · Các lớp: mỗi lớp làm gì
Phần này giải thích kỹ **một lần**. Phần M2 chỉ giải thích những gì mới.

#### Conv2d (tích chập 3×3)
- **Làm gì:** trượt một "bộ lọc" 3×3 trên ảnh. Tại mỗi vị trí, nhân từng ô của bộ lọc với ô ảnh nằm dưới nó rồi cộng lại. Mỗi bộ lọc học một mẫu riêng (cạnh dọc, cạnh ngang, màu…).
- **Kênh ra:** có $C_{out}$ bộ lọc thì ra $C_{out}$ kênh, ví dụ Conv 3 → 32 tạo ra 32 bản đồ đặc trưng.
- **Kích thước:** `padding=1` thêm viền 0 quanh ảnh, nên cao × rộng giữ nguyên.

$$y_{o,i,j} = b_o + \sum_{c=1}^{C_{in}}\sum_{u=-1}^{1}\sum_{v=-1}^{1} w_{o,c,u,v}\; x_{c,\,i+u,\,j+v}$$

- **Số tham số:** $3\cdot3\cdot C_{in}\cdot C_{out} + C_{out}$ (bias). Ví dụ conv đầu của M1 là 3·3·3·32 + 32 = **896**.
- **Ví dụ số** (ảnh 5×5 một kênh, bộ lọc "cạnh dọc"):

```
ảnh x                 bộ lọc w          ô (1,1): cửa sổ 3×3 quanh nó
1 2 0 1 3             1 0 -1            [1 2 0]   (1·1+2·0+0·-1) = 1
0 1 3 2 1             1 0 -1            [0 1 3] → (0·1+1·0+3·-1) = -3
2 0 1 0 2             1 0 -1            [2 0 1]   (2·1+0·0+1·-1) = 1
1 3 2 1 0                                         tổng = -1
0 1 0 2 1
kết quả đủ 5×5 (padding=1):
-3 -2  0 -1  3
-3 -1  0 -2  3
-4 -3  1  3  3
-4  0  1  0  3
-4 -1  1  1  3
```

#### BatchNorm2d (BN)
- **Làm gì:** với mỗi kênh, đưa giá trị trong cả batch về trung bình 0 và phương sai 1, rồi cho mạng tự học lại hệ số $\gamma$ (độ giãn) và $\beta$ (độ dịch).
- **Tác dụng:** đầu vào của lớp sau luôn ở thang đo ổn định, nên train nhanh hơn và dùng được lr lớn.

$$\hat x = \frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y = \gamma\hat x + \beta$$

- **Ví dụ:** `[2, 4, 6, 8]` có $\mu = 5$, $\sigma^2 = 5$ → $\hat x$ = `[-1,34; -0,45; 0,45; 1,34]`. Lúc đầu $\gamma = 1$, $\beta = 0$.
- **Số tham số:** $2C$ (γ và β), ví dụ BN 32 kênh có 64 tham số.
- **Lưu ý:** ở M2, conv đứng ngay trước BN dùng `bias=False`, vì β của BN đã làm việc dịch rồi ([`scratch_models.py:25`](../scratch_models.py#L25)).

#### ReLU
- **Làm gì:** số âm thành 0, số dương giữ nguyên. Đây là phần phi tuyến: nếu không có nó, nhiều lớp conv chồng lên nhau vẫn chỉ tương đương một phép tuyến tính.

$$\text{ReLU}(x) = \max(0, x)$$

- **Ví dụ:** áp ReLU lên kết quả conv ở trên: `-3 -2 0 -1 3` → `0 0 0 0 3`.
- **Vì sao chọn ReLU:** tính rất rẻ, và đạo hàm bằng 1 khi $x > 0$ nên gradient không bị nhỏ dần qua các lớp.

#### MaxPool2d(2)
- **Làm gì:** chia bản đồ đặc trưng thành các ô 2×2 và giữ **giá trị lớn nhất** mỗi ô. Cao × rộng giảm một nửa, số kênh giữ nguyên, không có tham số.
- **Tác dụng:** giảm 4 lần lượng tính toán, và giúp mạng "nhìn" vùng rộng hơn ở lớp sau.

$$y_{i,j} = \max\big(x_{2i,2j},\,x_{2i,2j+1},\,x_{2i+1,2j},\,x_{2i+1,2j+1}\big)$$

- **Ví dụ** (góc 4×4 của kết quả ReLU):

```
0 0 0 0
0 0 0 0      →     0 0
0 0 1 3            0 3
0 0 1 0
```

#### Global Average Pooling (GAP, `AdaptiveAvgPool2d(1)`)
- **Làm gì:** lấy trung bình mỗi kênh trên toàn bộ cao × rộng. Một kênh 28×28 trở thành 1 số, nên `256×28×28` → `256`.

$$y_c = \frac{1}{HW}\sum_{i,j} x_{c,i,j}$$

- **Ví dụ:** `[[1, 3], [5, 7]]` → (1+3+5+7)/4 = **4**.
- **Vì sao dùng thay vì Flatten:** Flatten tạo 256·28·28 = 200.704 số và cần một lớp Linear rất lớn. GAP có 0 tham số.

#### Dropout(p)
- **Làm gì:** khi train, mỗi lần chạy ngẫu nhiên tắt (đặt bằng 0) một tỉ lệ $p$ các số. Các số còn lại được nhân $1/(1-p)$ để tổng giữ cùng thang đo. Khi đánh giá thì không tắt số nào.
- **Tác dụng:** mạng không được dựa vào một vài đặc trưng duy nhất, nên bớt overfit.
- **Giá trị dùng:** M1 dùng $p = 0{,}4$, M2 dùng $p = 0{,}3$.
- **Ví dụ:** với $p = 0{,}4$, `[1, 2, 3, 4, 5]` có thể thành `[1,67; 0; 5; 0; 8,33]` (nhân 1/0,6).

#### Linear (lớp phân loại)
- **Làm gì:** nhân vector đặc trưng với ma trận trọng số để ra **30 điểm số (logit)**, mỗi lớp món ăn một điểm.

$$z = Wx + b,\quad W\in\mathbb{R}^{30\times C}$$

- **Số tham số:** $C\cdot30 + 30$. M1 có 256·30 + 30 = **7.710**, M2 có 512·30 + 30 = 15.390.

### Slide 10 · M1: ma trận biến đổi qua từng lớp
Code ở [`src/cnn_baseline.py:31`](../../src/cnn_baseline.py#L31):

```python
nn.Conv2d(3, 32, 3, padding=1),   nn.BatchNorm2d(32),  nn.ReLU(), nn.MaxPool2d(2),   # stage 1
nn.Conv2d(32, 64, 3, padding=1),  nn.BatchNorm2d(64),  nn.ReLU(), nn.MaxPool2d(2),   # stage 2
nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),   # stage 3
nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1),  # stage 4
nn.Flatten(), nn.Dropout(0.4), nn.Linear(256, num_classes)
```

| Lớp | Vào | Ra | Tham số | Con số thay đổi vì |
|---|---|---|---|---|
| Ảnh | | `3×224×224` | | 3 kênh RGB, 224×224 pixel |
| **Stage 1** Conv 3→32 | `3×224×224` | `32×224×224` | 896 | 32 bộ lọc → 32 kênh, padding giữ 224 |
| BN + ReLU | `32×224×224` | `32×224×224` | 64 | chỉ đổi giá trị, không đổi kích thước |
| MaxPool | `32×224×224` | `32×112×112` | 0 | 224/2 |
| **Stage 2** Conv 32→64, BN, ReLU, Pool | `32×112×112` | `64×56×56` | 18.496 + 128 | 64 kênh, 112/2 |
| **Stage 3** Conv 64→128, BN, ReLU, Pool | `64×56×56` | `128×28×28` | 73.856 + 256 | 128 kênh, 56/2 |
| **Stage 4** Conv 128→256, BN, ReLU | `128×28×28` | `256×28×28` | 295.168 + 512 | 256 kênh |
| GAP | `256×28×28` | `256` | 0 | trung bình mỗi kênh |
| Dropout 0,4 | `256` | `256` | 0 | |
| Linear | `256` | `30` | 7.710 | 30 lớp món ăn |
| **Tổng** | | | **397.086** | |

Quy luật: **càng sâu thì kênh tăng gấp đôi, cao × rộng giảm một nửa.** Mạng đổi "độ phân giải không gian" lấy "số loại đặc trưng".

**Receptive field** là vùng ảnh gốc mà một ô ở lớp cuối "nhìn thấy". Công thức đi dọc mạng: $r \mathrel{+}= (k-1)\cdot j$, rồi $j \mathrel{*}= \text{stride}$. M1 chỉ có **38 px** trên ảnh 224 px, tức là mỗi ô chỉ thấy một mảnh nhỏ của đĩa đồ ăn ([`scratch_models.py:63`](../scratch_models.py#L63)).

### Slide 9 · Công thức train (dùng chung cho M1 và M2)
Thông số ở [`colab/experiments.py:46`](../experiments.py#L46): `lr=1e-3, label_smoothing=0.05, epochs=30, patience=6`, batch 32, seed 42. M1L và M2L chỉ đổi `epochs=60`.

#### Softmax + Cross-entropy (hàm loss)
- **Softmax** biến 30 logit thành 30 xác suất có tổng bằng 1.
- **Cross-entropy** phạt khi xác suất của lớp đúng nhỏ.

$$p_k = \frac{e^{z_k}}{\sum_j e^{z_j}},\qquad L = -\sum_k q_k \log p_k$$

- **Ví dụ** (3 lớp, lớp đúng là lớp 0): logit $z$ = `[2; 1; 0,1]` → $p$ = `[0,659; 0,242; 0,099]` → $L = -\log 0{,}659 = 0{,}417$.

#### Label smoothing 0,05
- **Làm gì:** thay vì bắt mạng tin 100% vào nhãn đúng, đáp án mục tiêu $q$ chia một ít xác suất cho các lớp khác.

$$q_{đúng} = 1-\varepsilon+\varepsilon/K,\qquad q_{khác} = \varepsilon/K$$

- **Với 30 lớp, ε = 0,05:** lớp đúng nhận 0,9517, mỗi lớp còn lại nhận 0,0017.
- **Ví dụ trên:** loss từ 0,417 tăng lên **0,465**, vì mạng bị phạt nhẹ khi quá tự tin.
- **Tác dụng:** hữu ích khi có những cặp món rất giống nhau (bún bò ↔ bún riêu) và vài nhãn có thể sai.
- **Code:** `nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)` ở [`train_arch.py:150`](../train_arch.py#L150).

#### Một bước train (backpropagation)

```python
# colab/train_arch.py:194
optimizer.zero_grad()            # xoá gradient cũ
logits = model(images)           # forward: 32×3×224×224 → 32×30
loss = criterion(logits, labels) # cross-entropy
loss.backward()                  # tính ∂L/∂w cho mọi tham số
optimizer.step()                 # cập nhật w bằng AdamW
```

#### AdamW (lr 1e-3, weight decay 1e-4)
- **Làm gì:** cập nhật trọng số theo gradient, nhưng mỗi tham số có một bước đi riêng.
  - $m$ là trung bình động của gradient, đóng vai trò "quán tính".
  - $v$ là trung bình động của gradient², dùng để chia nhỏ bước đi ở những tham số dao động mạnh.
  - Weight decay kéo trọng số về 0 một chút, chống overfit.

$$m \leftarrow 0{,}9m + 0{,}1g,\quad v \leftarrow 0{,}999v + 0{,}001g^2,\quad w \leftarrow w - \text{lr}\Big(\frac{\hat m}{\sqrt{\hat v}+\epsilon} + \lambda w\Big)$$

- **Code:** [`train_arch.py:116`](../train_arch.py#L116).

#### ReduceLROnPlateau (factor 0,5, patience 1)
- **Làm gì:** sau mỗi epoch xem val accuracy. Nếu **2 epoch liền không tăng** thì giảm lr còn một nửa (1e-3 → 5e-4 → …).
- **Tác dụng:** lúc đầu bước lớn để học nhanh, về sau bước nhỏ để tinh chỉnh.
- **Code:** [`train_arch.py:128`](../train_arch.py#L128).
- **Ví dụ thật (M2L):** lr giảm ở epoch 19, 28, 31, 36, 45, 48, 50. Lúc đạt val tốt nhất (epoch 45) lr chỉ còn 3,125e-5.

#### Early stopping (patience 6) và lưu model tốt nhất
- Mỗi epoch, nếu val accuracy cao hơn mức tốt nhất thì lưu `best.pt`.
- Nếu **6 epoch liền** không vượt được thì dừng sớm. Ví dụ M2L: tốt nhất ở epoch 45, các epoch 46–51 không vượt được nên dừng ở 51.
- Test chỉ chạy **một lần** trên `best.pt` ([`train_arch.py:209`](../train_arch.py#L209), [`:222`](../train_arch.py#L222), [`:226`](../train_arch.py#L226)).

### Slide 11 · Kết quả M1 và điểm yếu
| Run | Val | Test | Macro-F1 | Ghi chú |
|---|---|---|---|---|
| M1 (30 epoch) | 68,2% | 69,4% | 0,687 | |
| M1L (cho tới 60 epoch) | 69,6% | 70,0% | 0,694 | dừng sớm ở epoch 45, epoch tốt nhất 39 |

- **Điểm yếu là underfit**: train accuracy (67%) còn *thấp hơn* val. Train thêm 15 epoch chỉ được +1,4 điểm.
- **Nguyên nhân là mạng quá nhỏ**: chỉ 4 conv, 397 nghìn tham số, receptive field 38 px. Đây là thiếu sức chứa, không phải thiếu thời gian train.

---

## Phần 3: Tinh chỉnh M2 → M2L (slide 12–16)

M2 dùng khung ở [`scratch_models.py:34`](../scratch_models.py#L34):
- 5 stage với số kênh `32-64-128-256-512` ([`:10`](../scratch_models.py#L10)).
- MaxPool sau stage 1–4.
- Cuối mạng là **GAP → Dropout 0,3 → Linear 512→30**.

### Slide 12 · M2: CNN sâu (2 conv mỗi stage)
**Thay đổi so với M1:**
- Mỗi stage có 2 conv 3×3 thay vì 1.
- Thêm stage 5 (512 kênh).
- Conv dùng `bias=False` vì BN đứng ngay sau.

```python
# colab/scratch_models.py:52
def _plain_stage(c_in, c_out, ...):
    return nn.Sequential(ConvBNAct(c_in, c_out), ConvBNAct(c_out, c_out))   # Conv-BN-ReLU ×2
```

**Bên trong stage 2** (`32×112×112` → `64×112×112`):

| Lớp | Vào | Ra | Tham số |
|---|---|---|---|
| Conv 32→64 (không bias) | `32×112×112` | `64×112×112` | 3·3·32·64 = 18.432 |
| BN + ReLU | | `64×112×112` | 128 |
| Conv 64→64 | `64×112×112` | `64×112×112` | 3·3·64·64 = 36.864 |
| BN + ReLU | | `64×112×112` | 128 |

**Cả mạng:**

| Khối | Vào | Ra | Tham số |
|---|---|---|---|
| Stage 1 + Pool | `3×224×224` | `32×112×112` | 10.208 |
| Stage 2 + Pool | `32×112×112` | `64×56×56` | 55.552 |
| Stage 3 + Pool | `64×56×56` | `128×28×28` | 221.696 |
| Stage 4 + Pool | `128×28×28` | `256×14×14` | 885.760 |
| Stage 5 (không pool) | `256×14×14` | `512×14×14` | 3.540.992 |
| GAP → Dropout → Linear | `512×14×14` | `30` | 15.390 |
| **Tổng** | | | **4.729.598** |

- **Vì sao 2 conv 3×3:** hai conv 3×3 chồng lên nhau nhìn được vùng 5×5, có thêm 1 ReLU (phi tuyến hơn) và ít tham số hơn một conv 5×5 ($2\cdot9C^2 < 25C^2$).
- **Receptive field** sau mỗi stage: 6 → 16 → 36 → 76 → **140 px**, gấp khoảng 3,7 lần M1, nên mạng nhìn được gần cả đĩa đồ ăn.
- **75% tham số nằm ở stage 5** (3.540.992), vì tham số conv tỉ lệ với kênh vào × kênh ra.

### Slide 13 · Kết quả M2 và điểm yếu
- **Kết quả:** val 79,3%, test 78,8%, macro-F1 0,783, tức là **+11,2 điểm** val so với M1.
- **Đã sửa underfit:** train 88,7% > val 79,3%, mạng đã đủ sức chứa.
- **Điểm yếu ①, chưa hội tụ:** epoch tốt nhất là 30, đúng epoch cuối. 3 epoch cuối val là 78,4% → 78,1% → 79,3%, vẫn đang đi lên.
- **Điểm yếu ②, học chậm:** tới epoch 19 val mới đạt 70%. Khi lr còn 1e-3, val dao động mạnh (ví dụ epoch 12: 61% → 57%). Sau mỗi lần lr giảm (epoch 19, 28) val ổn định hơn và nhảy lên.
- **Bước tiếp theo:** mạng còn đang học, nên cho thêm epoch. Đó là M2L.

### Slide 14 · M2L: train M2 lâu hơn
**Thay đổi so với M2:** chỉ một dòng, `epochs=60` ([`experiments.py:55`](../experiments.py#L55)). Kiến trúc, lr, seed, dữ liệu giữ nguyên. Early stopping (patience 6) tự quyết khi nào dừng.

| Run | Epoch tốt nhất | Train | Val | Test | Macro-F1 |
|---|---|---|---|---|---|
| M2 (tối đa 30) | 30 | 88,7% | 79,3% | 78,8% | 0,783 |
| M2L (tối đa 60, dừng ở 51) | 45 | 94,2% | 80,4% | 80,1% | 0,801 |

- **Đã hội tụ:** val tốt nhất 80,4% ở epoch 45, 6 epoch sau không tăng nên dừng ở 51.
- **Được bao nhiêu:** val +1,0, test +1,3, macro-F1 0,783 → 0,801. Tốn thêm 39 phút train (107 so với 68 phút).
- **Điểm yếu còn lại là overfit:** train − val = 94,2 − 80,4 = **13,8 điểm** (M2 là 9,3). Mạng bắt đầu học thuộc tập train, nên bước tiếp theo nếu có là regularize (augmentation, dropout mạnh hơn), không phải train lâu hơn.
- **Nếu thầy hỏi "27 epoch đầu sao giống M2 y hệt?":** run M2L bị ngắt giữa chừng và chạy tiếp từ checkpoint epoch 28. Trước đó cùng seed, cùng máy nên số trùng khớp M2; từ epoch 28 thứ tự trộn ảnh khác đi nên số lệch nhẹ.
- **M2L chính là mô hình cuối** vì có val cao nhất trong 4 run.

### Slide 15–16 · Learning curve (accuracy, loss)
Đây là hình gốc notebook lưu khi train ([`colab/results/<run>/learning_curves.png`](../results/M2L_cnn_deep_e60/learning_curves.png)), mỗi slide cắt một nửa (accuracy hoặc loss) của cả 4 run.

| Run | Val tốt nhất | Epoch | Train − val | Train loss cuối | Val loss cuối |
|---|---|---|---|---|---|
| M1 | 68,2% | 28 | −2,7 | 1,48 | 1,45 |
| M1L | 69,6% | 39 | −2,6 | 1,44 | 1,41 |
| M2 | 79,3% | 30 | +9,3 | 0,80 | 1,09 |
| M2L | 80,4% | 45 | +13,8 | 0,64 | 1,06 |

- **Train − val âm** (M1, M1L): đường train nằm *dưới* đường val, dấu hiệu underfit. Train thêm cũng không đổi.
- **Train − val dương và lớn dần** (M2 → M2L): mạng bắt đầu học thuộc tập train.
- **Loss của M2L:** từ epoch 36 val loss đi ngang (1,05–1,07) trong khi train loss vẫn giảm (0,71 → 0,64). Đó là lý do early stopping dừng.
- **Loss không về 0** vì label smoothing đặt mục tiêu 0,95 thay vì 1, và train loss tính trên ảnh đã augment.
- **Các bậc nhảy** trên đường cong là lúc ReduceLROnPlateau giảm lr một nửa.

---

## Phần 4: Kết quả (slide 17–21)

### Slide 17 · So sánh 4 run và chọn M2L
| | M1 | M1L | M2 | **M2L** |
|---|---|---|---|---|
| Tham số | 397.086 | 397.086 | 4.729.598 | **4.729.598** |
| Val | 68,2% | 69,6% | 79,3% | **80,4%** |
| Test | 69,4% | 70,0% | 78,8% | **80,1%** |
| Macro-F1 | 0,687 | 0,694 | 0,783 | **0,801** |
| Top-3 | 86,8% | 87,6% | 91,6% | **92,7%** |

- Nhóm chọn mạng theo **val**, không theo test. Test chỉ dùng để báo cáo, nên nó vẫn là "đề thi chưa xem". Thứ tự 4 run trên test giống hệt trên val.
- **Kiến trúc mang lại nhiều nhất:** M1 → M2 +11,2 điểm val. Train thêm chỉ nhích: M1L +1,4, M2L +1,0.
- **Sai số ±1,3 điểm** là khoảng tin cậy 95%: $\pm1{,}96\sqrt{p(1-p)/n}$ với $p \approx 0{,}8$, $n = 3.746$. M2L hơn M2 1,3 điểm test, đúng bằng sai số, nên chỉ nói "nhỉnh hơn", không nói "chắc chắn tốt hơn".
- **Top-3** là tỉ lệ ảnh có đáp án đúng nằm trong 3 lớp mạng cho điểm cao nhất.

### Slide 18 · Precision, recall, F1, macro-F1
Cách tính cho **từng lớp**:
- **Precision** = TP / (TP + FP): trong số ảnh mạng đoán là "phở", có bao nhiêu ảnh đúng là phở.
- **Recall** = TP / (TP + FN): trong số ảnh phở thật, mạng bắt được bao nhiêu.
- **F1** là trung bình điều hoà của hai số trên. Nó chỉ cao khi *cả hai* đều cao.

$$F1 = \frac{2PR}{P+R},\qquad \text{macro-F1} = \frac{1}{30}\sum_{k=1}^{30} F1_k$$

- **Ví dụ:** TP = 8, FP = 2, FN = 4 → P = 0,8, R = 0,667, F1 = **0,727**.
- **Vì sao dùng macro-F1:** dữ liệu lệch 3,5 lần. Macro-F1 cho mỗi lớp trọng số như nhau, nên lớp nhỏ như bánh pía không bị lấn át.
- **M2L:** macro-F1 0,801 (precision 0,804, recall 0,801), F1 từng lớp từ 0,59 (bánh canh) đến 0,93 (bún đậu mắm tôm).
- **7 lớp dưới 0,75:** bánh canh, hủ tiếu, bánh đúc, bánh tét, phở, bánh chưng, bánh bột lọc. Chủ yếu là món nước có sợi và món gói lá.
- **Code:** `classification_report` ở [`colab/evaluation.py:47`](../evaluation.py#L47).

### Slide 19 · Confusion matrix
Ma trận **30×30**: hàng là nhãn thật, cột là nhãn mạng đoán. Đường chéo là số ảnh đúng (M2L đúng 3.002/3.746 ảnh test), các ô ngoài đường chéo là các cặp bị nhầm.

Lỗi dồn vào những món trông giống nhau:
- bánh canh → hủ tiếu: 19 ảnh;
- bánh tét → bánh chưng: 19 ảnh;
- bún riêu → bún bò Huế: 18 ảnh;
- phở → bún bò Huế: 17 ảnh.

Bún bò Huế, lớp nhiều ảnh nhất, có mặt trong 5/7 cặp nhầm nhiều nhất: các món nước có sợi hay bị kéo về nó.

### Slide 20 · Ảnh bị đoán sai
Có 15 ảnh sai mà M2L tự tin nhất ([`colab/results/M2L_cnn_deep_e60/misclassified_top15.png`](../results/M2L_cnn_deep_e60/misclassified_top15.png)). Nhiều lỗi đến từ chính ảnh:
- món gói lá nhìn bên ngoài giống nhau (bánh chưng ↔ bánh tét, nem chua → bánh chưng);
- món nước có sợi bị đoán thành bún bò Huế;
- bánh đổ khuôn tròn, vàng, có tôm (bánh căn, bánh xèo → bánh khọt);
- ảnh chụp cả mâm nhiều món.

Ảnh "bánh đúc" trong hình trông như nem chua, *có thể* là nhãn sai; nhóm chưa kiểm tra lại bằng tay.

### Slide 21 · Demo
Ứng dụng Streamlit ([`colab/demo_app.py`](../demo_app.py)):

```bash
VNFOOD_MODEL="<Drive>/DL/vnfood_colab/runs/M2L_cnn_deep_e60/best.pt" .venv/bin/python -m streamlit run colab/demo_app.py
```

- Ảnh tải lên đi qua đúng tiền xử lý lúc đánh giá (Resize 256 → CenterCrop 224 → Normalize), vào M2L, rồi softmax.
- App hiện **top-3** món kèm xác suất. Nếu xác suất cao nhất dưới ngưỡng (mặc định 70%) thì báo "Chưa xác định được món ăn".
- Tốc độ: khoảng 7,4 ms/ảnh trên CPU Mac M4, khoảng 529 ảnh/giây trên GPU `mps`.

---

## Phần 5: Kết luận (slide 22–23) và phụ lục (24–26)
- **Mô hình cuối là M2L:** test 80,1%, macro-F1 0,801, top-3 92,7%, 4,7 triệu tham số, tự thiết kế và train từ đầu, không dùng model có sẵn.
- **Hạn chế:** mỗi cấu hình chỉ 1 seed; M2L đã overfit (train − val +13,8); 7 lớp còn F1 dưới 0,75.
- **Hướng phát triển:** chạy 3 seed mỗi cấu hình; regularize mạnh hơn; lọc ảnh nhiều món; thêm ảnh cho các cặp dễ nhầm.
- **5 bài học** (slide 23):
  1. Đủ sức chứa trước, regularize sau. M1 underfit, M2 thêm tầng và kênh được +11,2 điểm.
  2. Làm sạch dữ liệu trước khi chia tập: loại 250 ảnh trùng, trong đó 52 ảnh mang 2 nhãn.
  3. Train thêm không thay được kiến trúc: gấp đôi giới hạn epoch chỉ được M1 +1,4, M2 +1,0.
  4. Train − val chỉ ra bước tiếp theo: M1 −2,7 thì cần sức chứa, M2L +13,8 thì cần regularize.
  5. Chênh lệch cỡ sai số (±1,3) thì nói thận trọng: M2L hơn M2 1,3 điểm test, chỉ nói "nhỉnh hơn".
- **Phụ lục** (slide 24–26), mở khi bị hỏi sâu:
  - Phụ lục 1: cấu hình từng run (optimizer, lr, epoch, thời gian train).
  - Phụ lục 2: 6 lớp yếu nhất của M2L và F1 của chúng qua cả 4 run.
  - Phụ lục 3: tóm tắt kiến trúc M1, M2 (tham số, MACs, vùng nhìn, tốc độ).
