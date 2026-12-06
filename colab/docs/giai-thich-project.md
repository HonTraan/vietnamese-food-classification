# Giải thích project theo slide

Tài liệu cho cả nhóm đọc để hiểu và thuyết trình. Thứ tự đi theo slide (`colab/slides/deck.json`). Mỗi khái niệm gồm: **làm gì** → **công thức** → **ví dụ số** → **code**.

Mọi kích thước tensor, số tham số và ví dụ số trong tài liệu đều lấy từ việc chạy code thật (forward 1 ảnh ngẫu nhiên trên CPU), không tự tính tay.

## Mục lục
0. [Code ở đâu](#0-code-ở-đâu)
1. [Phần 1: Dữ liệu (slide 3–6)](#phần-1-dữ-liệu-slide-36)
2. [Phần 2: M1 và các lớp cơ bản (slide 7–11)](#phần-2-m1-và-các-lớp-cơ-bản-slide-711)
3. [Phần 3: Tinh chỉnh M2 → M3 → M4 (slide 12–19)](#phần-3-tinh-chỉnh-m2--m3--m4-slide-1219)
4. [Phần 4: Kết quả (slide 20–24)](#phần-4-kết-quả-slide-2024)
5. [Phần 5: Kết luận (slide 25–26)](#phần-5-kết-luận-slide-2526)

---

## 0. Code ở đâu

| Việc | File |
|---|---|
| Làm sạch dữ liệu, chia train/val/test | [`src/data_cleaning.py`](../../src/data_cleaning.py) |
| Resize, augmentation, chuẩn hoá | [`src/dataset.py:72`](../../src/dataset.py#L72) |
| M1 (`CNNBaseline`) | [`src/cnn_baseline.py:31`](../../src/cnn_baseline.py#L31) |
| M2, M3, M4 | [`colab/scratch_models.py`](../scratch_models.py) |
| Chọn mạng theo tên (`cnn`, `cnn_deep`, `cnn_res`, `cnn_light`) | [`colab/models_zoo.py:11`](../models_zoo.py#L11) |
| Thông số train của M1–M4 | [`colab/experiments.py:46`](../experiments.py#L46) |
| **Vòng lặp train** (loss, backward, AdamW, scheduler, early stopping) | [`colab/train_arch.py:133`](../train_arch.py#L133) |
| Đánh giá trên test (accuracy, F1, confusion matrix) | [`colab/evaluation.py:28`](../evaluation.py#L28) |
| Notebook bấm chạy | [`colab/notebooks/04_scratch.ipynb`](../notebooks/04_scratch.ipynb) |
| Kết quả từng run (history, metrics, hình) | [`colab/results/M3_cnn_res/`](../results/M3_cnn_res/) … |

Lệnh train một mạng (notebook chạy đúng lệnh này):

```bash
.venv/bin/python -m colab.train_arch --scratch M3 --runs-dir "<Drive>/DL/vnfood_colab/runs" --manifest "<manifest>"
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

### Slide 7 · Phương pháp: bậc thang M1 → M4
Mỗi mạng sửa đúng **một** điểm yếu của mạng trước. Cả 4 mạng dùng chung công thức train (slide 9), nên khác biệt về kết quả chỉ đến từ kiến trúc.

| Mạng | Thay đổi so với mạng trước | Sửa điểm yếu gì |
|---|---|---|
| M1 | 4 stage Conv–BN–ReLU–MaxPool | Mốc ban đầu |
| M2 | 2 conv mỗi stage, thêm stage 5, số kênh tới 512 | M1 underfit (thiếu sức chứa) |
| M3 | M2 + đường tắt (skip) quanh mỗi stage | M2 học chậm |
| M4 | M3 với conv 3×3 tách thành depthwise + pointwise | M3 nặng |

### Slide 8 · Các lớp: mỗi lớp làm gì
Phần này giải thích kỹ **một lần**. Phần M2–M4 chỉ giải thích những gì mới.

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
- **Lưu ý:** ở M2–M4, conv đứng ngay trước BN dùng `bias=False`, vì β của BN đã làm việc dịch rồi ([`scratch_models.py:31`](../scratch_models.py#L31)).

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
- **Giá trị dùng:** M1 dùng $p = 0{,}4$, M2–M4 dùng $p = 0{,}3$.
- **Ví dụ:** với $p = 0{,}4$, `[1, 2, 3, 4, 5]` có thể thành `[1,67; 0; 5; 0; 8,33]` (nhân 1/0,6).

#### Linear (lớp phân loại)
- **Làm gì:** nhân vector đặc trưng với ma trận trọng số để ra **30 điểm số (logit)**, mỗi lớp món ăn một điểm.

$$z = Wx + b,\quad W\in\mathbb{R}^{30\times C}$$

- **Số tham số:** $C\cdot30 + 30$. M1 có 256·30 + 30 = **7.710**, M2–M4 có 512·30 + 30 = 15.390.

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

**Receptive field** là vùng ảnh gốc mà một ô ở lớp cuối "nhìn thấy". Công thức đi dọc mạng: $r \mathrel{+}= (k-1)\cdot j$, rồi $j \mathrel{*}= \text{stride}$. M1 chỉ có **38 px** trên ảnh 224 px, tức là mỗi ô chỉ thấy một mảnh nhỏ của đĩa đồ ăn ([`scratch_models.py:109`](../scratch_models.py#L109)).

### Slide 9 · Công thức train (dùng chung cho M1–M4)
Thông số ở [`colab/experiments.py:46`](../experiments.py#L46): `lr=1e-3, label_smoothing=0.05, epochs=30, patience=6`, batch 32, seed 42.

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
- **Code:** `nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)` ở [`train_arch.py:151`](../train_arch.py#L151).

#### Một bước train (backpropagation)

```python
# colab/train_arch.py:195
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

- **Code:** [`train_arch.py:117`](../train_arch.py#L117).

#### ReduceLROnPlateau (factor 0,5, patience 1)
- **Làm gì:** sau mỗi epoch xem val accuracy. Nếu **2 epoch liền không tăng** thì giảm lr còn một nửa (1e-3 → 5e-4 → …).
- **Tác dụng:** lúc đầu bước lớn để học nhanh, về sau bước nhỏ để tinh chỉnh.
- **Code:** [`train_arch.py:129`](../train_arch.py#L129).

#### Early stopping (patience 6) và lưu model tốt nhất
- Mỗi epoch, nếu val accuracy cao hơn mức tốt nhất thì lưu `best.pt`.
- Nếu **6 epoch liền** không vượt được thì dừng sớm.
- Test chỉ chạy **một lần** trên `best.pt` ([`train_arch.py:210`](../train_arch.py#L210), [`:223`](../train_arch.py#L223), [`:227`](../train_arch.py#L227)).

### Slide 11 · Kết quả M1 và điểm yếu
| Run | Val | Test | Macro-F1 | Ghi chú |
|---|---|---|---|---|
| M1 (30 epoch) | 68,2% | 69,4% | 0,687 | |
| M1L (cho tới 60 epoch) | 69,6% | 70,0% | 0,694 | dừng sớm ở epoch 45, epoch tốt nhất 39 |

- **Điểm yếu là underfit**: train accuracy (67%) còn *thấp hơn* val. Train thêm 15 epoch chỉ được +1,4 điểm.
- **Nguyên nhân là mạng quá nhỏ**: chỉ 4 conv, 397 nghìn tham số, receptive field 38 px. Đây là thiếu sức chứa, không phải thiếu thời gian train.

---

## Phần 3: Tinh chỉnh M2 → M3 → M4 (slide 12–19)

M2–M4 dùng chung khung ở [`scratch_models.py:66`](../scratch_models.py#L66):
- 5 stage với số kênh `32-64-128-256-512` ([`:12`](../scratch_models.py#L12)).
- MaxPool sau stage 1–4.
- Cuối mạng là **GAP → Dropout 0,3 → Linear 512→30**.

Ba mạng chỉ khác nhau ở **bên trong một stage**.

### Slide 12–13 · M2: CNN sâu (2 conv mỗi stage)
**Thay đổi so với M1:**
- Mỗi stage có 2 conv 3×3 thay vì 1.
- Thêm stage 5 (512 kênh).
- Conv dùng `bias=False` vì BN đứng ngay sau.

```python
# colab/scratch_models.py:84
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
- **Kết quả:** val 79,3%, test 78,8%, macro-F1 0,783, tức là **+11,2 điểm** so với M1. Hết underfit.
- **Điểm yếu mới:** học chậm. Phải tới epoch 19 val mới đạt 70%, và epoch tốt nhất là 30, đúng epoch cuối, nên mạng chưa hội tụ hẳn. Mạng sâu 10 conv nên gradient đi về các lớp đầu yếu dần.

### Slide 14–15 · M3: thêm skip connection
**Thay đổi so với M2:** giữ nguyên 2 conv, nhưng thêm một **đường tắt** cộng thẳng đầu vào của stage vào đầu ra.

$$y = \text{ReLU}\big(\underbrace{\text{BN}(\text{Conv}(\text{ReLU}(\text{BN}(\text{Conv}(x)))))}_{\text{body}} + \text{skip}(x)\big)$$

- **Phép cộng cần cùng kích thước.** Stage đổi số kênh (ví dụ 32→64) nên skip phải dùng **conv 1×1 + BN** để đổi 32 kênh thành 64.
- **Conv 1×1 là gì:** tại mỗi pixel, trộn các kênh với nhau, tức là một Linear áp lên từng pixel. Số tham số là $C_{in}\cdot C_{out}$.

```python
# colab/scratch_models.py:44
self.body = Conv3×3 → BN → ReLU → Conv3×3 → BN
self.skip = nn.Identity() if c_in == c_out else nn.Sequential(nn.Conv2d(c_in, c_out, 1), BN)
def forward(self, x): return self.act(self.body(x) + self.skip(x))
```

**Bên trong stage 2:**

| Nhánh | Lớp | Vào | Ra | Tham số |
|---|---|---|---|---|
| body | Conv 3×3 32→64, BN, ReLU | `32×112×112` | `64×112×112` | 18.432 + 128 |
| body | Conv 3×3 64→64, BN | `64×112×112` | `64×112×112` | 36.864 + 128 |
| skip | Conv **1×1** 32→64, BN | `32×112×112` | `64×112×112` | 2.048 + 128 |
| | **cộng** rồi ReLU | hai tensor `64×112×112` | `64×112×112` | 0 |

- **Cả mạng:** kích thước từng stage giống hệt M2. Tham số tăng từ 4.729.598 lên **4.905.758** (+3,7%), đúng bằng phần các skip 1×1.
- **Vì sao skip giúp:** đạo hàm của $y = f(x) + x$ là $f'(x) + 1$. Số "+1" giúp gradient luôn có đường đi thẳng về các lớp đầu, không bị nhỏ dần qua nhiều lớp.
- **Kết quả:** val **82,3%**, test 81,3%, macro-F1 0,810, top-3 92,9%. Val đạt 70% ngay ở epoch 10 thay vì 19 như M2, tức là **học nhanh gấp đôi**.
- **Điểm yếu mới:** đây là mạng nặng nhất (4,9 triệu tham số, 3,39 G MACs, CPU 8,5 ms/ảnh).

### Slide 16–17 · M4: depthwise separable conv
**Thay đổi so với M3:** mỗi conv 3×3 (trừ conv đầu tiên, vì ảnh vào chỉ có 3 kênh) được tách thành 2 bước:
1. **Depthwise 3×3** (`groups=C`): mỗi kênh có một bộ lọc 3×3 riêng và **không trộn kênh**. Chỉ học mẫu không gian.
2. **Pointwise 1×1**: trộn các kênh với nhau.

$$\text{Conv thường: } 9\,C_{in}C_{out}\qquad\text{Depthwise + pointwise: } 9\,C_{in} + C_{in}C_{out}$$

- **Ví dụ** với 256 → 256: conv thường cần **589.824** tham số. Depthwise + pointwise cần 2.304 + 65.536 = **67.840**, ít hơn khoảng 8,7 lần.

```python
# colab/scratch_models.py:29
nn.Conv2d(c_in, c_in, 3, padding=1, groups=c_in)   # depthwise: mỗi kênh 1 bộ lọc
BN, ReLU
nn.Conv2d(c_in, c_out, 1)                            # pointwise: trộn kênh
BN
```

**Bên trong stage 2** (body có 2 × (DW + PW), skip giống M3):

| Lớp | Vào | Ra | Tham số |
|---|---|---|---|
| DW 3×3 (32 kênh), BN, ReLU | `32×112×112` | `32×112×112` | 288 + 64 |
| PW 1×1 32→64, BN, ReLU | `32×112×112` | `64×112×112` | 2.048 + 128 |
| DW 3×3 (64 kênh), BN, ReLU | `64×112×112` | `64×112×112` | 576 + 128 |
| PW 1×1 64→64, BN | `64×112×112` | `64×112×112` | 4.096 + 128 |
| skip 1×1 32→64, BN | `32×112×112` | `64×112×112` | 2.048 + 128 |

- **Cả mạng:** kích thước từng stage giống M2/M3. Tổng chỉ **735.838** tham số, ít hơn M3 6,7 lần.
- **Kết quả:** val 79,4%, test 79,4%. Mạng nhanh hơn (546 so với 414 ảnh/giây trên GPU, 5,7 so với 8,5 ms trên CPU) nhưng **thấp hơn M3 2,8 điểm** val.
- **Điểm yếu:** khoảng cách train − val lớn nhất (+15 điểm), tức là overfit nhiều nhất.

### Slide 18–19 · Learning curve (accuracy, loss)
Đây là hình gốc notebook lưu khi train ([`colab/results/<run>/learning_curves.png`](../results/M3_cnn_res/learning_curves.png)).
- **M1:** đường train nằm *dưới* đường val (chênh −2,7 điểm), dấu hiệu underfit.
- **M2–M4:** train vượt val, chênh +9,3 / +10,0 / +15,0 điểm ở epoch tốt nhất. Val loss đi ngang trong khi train loss còn giảm, nghĩa là mạng bắt đầu nhớ dữ liệu train (overfit).

---

## Phần 4: Kết quả (slide 20–24)

### Slide 20 · So sánh và chọn M3
| | M1 | M2 | **M3** | M4 |
|---|---|---|---|---|
| Tham số | 397.086 | 4.729.598 | **4.905.758** | 735.838 |
| Val | 68,2% | 79,3% | **82,3%** | 79,4% |
| Test | 69,4% | 78,8% | **81,3%** | 79,4% |
| Macro-F1 | 0,687 | 0,783 | **0,810** | 0,792 |

Nhóm chọn mạng theo **val**, không theo test. Test chỉ dùng để báo cáo, nên nó vẫn là "đề thi chưa xem". Chênh lệch dưới khoảng ±1,3 điểm coi là nhiễu.

### Slide 21 · Precision, recall, F1, macro-F1
Cách tính cho **từng lớp**:
- **Precision** = TP / (TP + FP): trong số ảnh mạng đoán là "phở", có bao nhiêu ảnh đúng là phở.
- **Recall** = TP / (TP + FN): trong số ảnh phở thật, mạng bắt được bao nhiêu.
- **F1** là trung bình điều hoà của hai số trên. Nó chỉ cao khi *cả hai* đều cao.

$$F1 = \frac{2PR}{P+R},\qquad \text{macro-F1} = \frac{1}{30}\sum_{k=1}^{30} F1_k$$

- **Ví dụ:** TP = 8, FP = 2, FN = 4 → P = 0,8, R = 0,667, F1 = **0,727**.
- **Vì sao dùng macro-F1:** dữ liệu lệch 3,5 lần. Macro-F1 cho mỗi lớp trọng số như nhau, nên lớp nhỏ như bánh pía không bị lấn át.
- **M3:** macro-F1 0,810, F1 từng lớp từ 0,61 đến 0,96.
- **Code:** `classification_report` ở [`colab/evaluation.py:47`](../evaluation.py#L47).

### Slide 22 · Confusion matrix
Ma trận **30×30**: hàng là nhãn thật, cột là nhãn mạng đoán. Đường chéo là số ảnh đúng (M3 đúng 3.044/3.746 ảnh test), các ô ngoài đường chéo là các cặp bị nhầm.

Lỗi dồn vào những món trông giống nhau:
- bánh tét → bánh chưng: 24 ảnh;
- bánh canh → hủ tiếu: 18 ảnh;
- bún bò Huế → phở: 13 ảnh;
- bánh khọt → bánh xèo: 10 ảnh.

### Slide 23 · Ảnh bị đoán sai
Có 15 ảnh sai mà mạng tự tin nhất ([`colab/results/M3_cnn_res/misclassified_top15.png`](../results/M3_cnn_res/misclassified_top15.png)). Nhiều lỗi đến từ chính ảnh: một khung có nhiều món, hoặc món gói trong lá không nhìn thấy nhân.

### Slide 24 · Demo
Ứng dụng Streamlit chạy với `VNFOOD_MODEL=".../runs/M3_cnn_res/best.pt"`.

---

## Phần 5: Kết luận (slide 25–26)
- **Mô hình cuối là M3:** test 81,3%, macro-F1 0,810, train từ đầu, không dùng model có sẵn.
- **5 bài học** (slide 26):
  1. Cho mạng đủ sức chứa trước, regularize sau. M1 underfit, M2 thêm tầng và kênh được +11,2 điểm.
  2. Làm sạch dữ liệu trước khi chia tập: loại 250 ảnh trùng, trong đó 52 ảnh mang 2 nhãn.
  3. Skip connection giúp hội tụ nhanh: val đạt 70% ở epoch 10 thay vì 19, chỉ thêm 3,7% tham số.
  4. Ít phép tính không có nghĩa là nhanh tương ứng: M4 ít MACs hơn M3 6,2 lần nhưng trên GPU chỉ nhanh 1,3 lần.
  5. Chênh lệch nhỏ hơn sai số (±1,3) thì không kết luận được, ví dụ M4 và M2 chỉ chênh 0,1 điểm.
- **Phụ lục** (slide 27–30): bảng từng lớp của M3, bảng thông số, 6 lớp yếu nhất, bảng 4 mạng.
