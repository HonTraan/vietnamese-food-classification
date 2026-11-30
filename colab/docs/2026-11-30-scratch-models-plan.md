# Mạng tự xây M1–M4 + ablation A1–A3: kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Mục tiêu:** Thêm 3 mạng CNN tự viết (M2 sâu, M3 sâu + skip, M4 nhẹ), chạy lại M1 với cùng công thức, và thêm 3 ablation (bỏ BN, SGD, GELU). Các run đều có trong một notebook mới để bạn chạy trên Mac M4.

**Kiến trúc:**
- Module mới `colab/scratch_models.py` chỉ dùng `torch.nn`.
- `models_zoo.build` nhận thêm 3 tên arch và cờ `use_bn`/`activation`.
- `experiments.py` có thêm registry `SCRATCH` (M1–M4) và `ablations(base)` (A1–A3).
- `train_arch.py` chọn optimizer theo `cfg.optimizer`. Mọi arch train từ đầu dùng ReduceLROnPlateau.
- Notebook mới `04_scratch` chứa mọi run. Bạn chạy notebook, executor không chạy.

**Tech stack:** PyTorch (`torch.nn`), pytest, `.venv` (Python 3.12).

**Spec:** `colab/docs/2026-11-30-scratch-models-design.md`

## Ràng buộc chung

- Chỉ sửa trong `colab/`. Không đụng `src/`, `app.py`, `README.md` gốc, `outputs/`, `tests/`, `models/best_model.pt`.
- **Không chạy notebook, không train thật.** Chỉ chạy `pytest` và smoke test trên CPU với dữ liệu giả.
- `colab/scratch_models.py` không được import `torchvision`.
- Không đặt tên mạng hay biến là "resnet" hay "mobilenet". Tên arch là `cnn_deep`, `cnn_res`, `cnn_light`.
- Công thức train M1–M4:
  - AdamW, lr 1e-3, weight decay 1e-4;
  - ReduceLROnPlateau(mode="max", factor 0,5, patience 1);
  - label smoothing 0,05, batch 32;
  - tối đa 30 epoch, early stopping patience 6;
  - augment bật, seed 42, `pretrained=False`.
- Mọi run chạy trên Mac M4 (`mps`).
- Lệnh test cả bộ: `.venv/bin/python -m pytest colab/tests -q`. Baseline là 68 passed.
- Push thẳng lên `main` (quy tắc của nhóm), mỗi task một commit. Cuối commit thêm `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Điểm cần soát kỹ

1. Nạp `tuning_base.json` cũ hoặc `config.json` của các run E/T cũ, những file không có trường `optimizer`/`use_bn`/`activation`, phải vẫn chạy: các trường mới có giá trị mặc định. Test ở Task 2.
2. Đặt cờ ablation (`use_bn=False`, `activation="gelu"`) cho arch `cnn`, hoặc cho arch pretrained, phải báo lỗi rõ ràng chứ không bị bỏ qua lặng lẽ. Test ở Task 1.
3. `use_bn=False` thì conv phải có bias. Nếu thiếu, mạng mất hẳn số hạng shift và A1 trở thành so sánh không công bằng. Test ở Task 1.
4. `slide_assets.model_summary` và `hyperparams_table` gặp arch tự xây: không gọi `freeze_backbone`, và scheduler ghi đúng ReduceLROnPlateau. Test ở Task 4.
5. Khi chọn base cho ablation, chỉ lấy trong M2–M4 theo val accuracy, không bao giờ theo test. Nếu M2–M4 chưa chạy xong thì báo lỗi. Test ở Task 2.

---

### Task 1: `colab/scratch_models.py` và đăng ký vào `models_zoo`

**Files:**
- Create: `colab/scratch_models.py`
- Modify: `colab/models_zoo.py` (`ARCHS`, `build`, thêm `SCRATCH_ARCHS`)
- Test: `colab/tests/test_scratch_models.py`. Sửa `colab/tests/test_models_zoo.py:6` để `PRETRAINABLE` loại mọi arch trong `SCRATCH_ARCHS`.

**Interfaces:**
- Produces:
  - `models_zoo.ARCHS` gồm `"cnn", "cnn_deep", "cnn_res", "cnn_light", "resnet50", "mobilenet_v3_large", "efficientnet_b0", "convnext_tiny"`.
  - `models_zoo.SCRATCH_ARCHS = ("cnn", "cnn_deep", "cnn_res", "cnn_light")`.
  - `build(arch, num_classes, pretrained=True, freeze_backbone=False, use_bn=True, activation="relu") -> nn.Module`.
  - `scratch_models.DeepCNN`, `ResidualCNN`, `LightCNN`, mỗi lớp có chữ ký `(num_classes, use_bn=True, activation="relu")`. Mỗi lớp có thuộc tính `.features` (đến trước GAP) và `.classifier` (GAP → Flatten → Dropout(0.3) → Linear(512, num_classes)), giống `CNNBaseline`.
  - `scratch_models.receptive_field(model: nn.Module) -> int`.

Kiến trúc phải khớp đúng mô tả dưới đây, vì test chốt số tham số:
- Kênh theo stage là `(32, 64, 128, 256, 512)`.
- `MaxPool2d(2)` đặt sau stage 1–4. Stage 5 không pool.
- Mọi conv 3×3 có `padding=1`, `bias = not use_bn`.
- **DeepCNN:** mỗi stage là `ConvBNAct(c_in, c)` rồi `ConvBNAct(c, c)`.
- **ResidualCNN:** mỗi stage là 1 `ResidualBlock(c_in, c)`.
  - Thân khối: `conv3×3 → BN → act → conv3×3 → BN`.
  - Nhánh skip là `Identity` nếu `c_in == c`. Nếu khác, là `Conv1×1(bias = not use_bn)` rồi BN.
  - Ra khỏi khối: `act(body + skip)`.
- **LightCNN:** giống ResidualCNN, nhưng mọi conv 3×3 có `c_in > 3` thay bằng `DepthwiseSeparable`:
  - `Conv3×3(groups=c_in)` → BN → act → `Conv1×1(c_in → c)` → BN, rồi act.
  - Conv cuối của thân khối bỏ act, vì act đặt sau phép cộng.
  - Conv đầu tiên (3 → 32) giữ là conv thường.
- `use_bn=False` thì thay BN bằng `nn.Identity()`.
- `activation` là `"relu"` (`nn.ReLU`) hoặc `"gelu"` (`nn.GELU`). Giá trị khác báo `ValueError`.

- [ ] **Step 1: Viết test lỗi.** File `colab/tests/test_scratch_models.py` gồm:

```python
SCRATCH = ["cnn_deep", "cnn_res", "cnn_light"]

@pytest.mark.parametrize("arch,params", [("cnn_deep", 4_729_598), ("cnn_res", 4_905_758), ("cnn_light", 735_838)])
def test_param_count(arch, params):
    assert models_zoo.count_params(models_zoo.build(arch, 30, pretrained=False)) == params

@pytest.mark.parametrize("arch", SCRATCH)
def test_output_and_feature_shape(arch):   # (2, 30) logits; model.features(x).shape == (2, 512, 14, 14)

@pytest.mark.parametrize("arch,rf", [("cnn", 38), ("cnn_deep", 140), ("cnn_res", 140), ("cnn_light", 140)])
def test_receptive_field(arch, rf):

def test_no_bn_uses_bias_and_no_batchnorm():   # cnn_deep use_bn=False: không có nn.BatchNorm2d, mọi Conv2d có bias
def test_gelu_replaces_relu():                 # cnn_res activation="gelu": có nn.GELU, không có nn.ReLU
def test_bad_activation_raises():              # activation="tanh" -> ValueError
def test_flags_rejected_for_cnn_and_pretrained():  # build("cnn", use_bn=False) và build("resnet50", activation="gelu") -> ValueError
def test_scratch_rejects_pretrained():         # build("cnn_deep", pretrained=True) và freeze_backbone=True -> ValueError
def test_no_torchvision_import():              # chuỗi "torchvision" không có trong Path(scratch_models.__file__).read_text()
def test_names_avoid_paper_models():           # "resnet" và "mobilenet" (không phân biệt hoa thường) không có trong mã nguồn
```

- [ ] **Step 2: Chạy test, xác nhận lỗi.**
  - Lệnh: `.venv/bin/python -m pytest colab/tests/test_scratch_models.py -q`
  - Kỳ vọng: lỗi `ModuleNotFoundError: colab.scratch_models`.
- [ ] **Step 3: Viết `scratch_models.py`**, gồm `ConvBNAct`, `ResidualBlock`, `DepthwiseSeparable`, ba lớp mạng và `receptive_field`.
  - `receptive_field` đi theo thứ tự `named_modules()`. Chỉ tính các `Conv2d`/`MaxPool2d` trên nhánh chính, bỏ qua module có tên chứa `skip`.
  - Công thức: `r += (k - 1) * j; j *= stride`.
- [ ] **Step 4: Sửa `models_zoo.build`.**
  - Arch trong `SCRATCH_ARCHS` bác `pretrained`/`freeze_backbone`, giống thông báo đang có cho `cnn`.
  - Arch `cnn` bác mọi cờ khác mặc định.
  - Arch pretrained cũng bác mọi cờ khác mặc định.
  - Sửa `PRETRAINABLE` trong test cũ thành `[a for a in ARCHS if a not in models_zoo.SCRATCH_ARCHS]`.
- [ ] **Step 5: Chạy cả bộ test.**
  - Lệnh: `.venv/bin/python -m pytest colab/tests -q`
  - Kỳ vọng: tất cả pass, nhiều hơn 68. `test_output_shape` lúc này cũng chạy cho 3 arch mới.
- [ ] **Step 6: Commit** `feat(colab): self-built CNNs (deep, residual, light) with receptive-field helper`.

### Task 2: Cấu hình run, train và CLI

**Files:**
- Modify: `colab/experiments.py`, `colab/train_arch.py` (dòng 129–133, `benchmark` dòng 233, `main`), `colab/compare.py` (`_order`, thêm `pin_scratch_base`)
- Test: `colab/tests/test_experiments.py`, `colab/tests/test_compare.py`, `colab/tests/test_train_smoke.py`

**Interfaces:**
- Consumes: `models_zoo.SCRATCH_ARCHS`, cùng các tham số `use_bn` và `activation` của `build` (Task 1).
- Produces:
  - **RunConfig** có thêm 3 trường mặc định: `optimizer: str = "adamw"`, `use_bn: bool = True`, `activation: str = "relu"`.
  - **`experiments.SCRATCH: dict[str, RunConfig]`**, khóa `M1`–`M4`:
    - `run_id` lần lượt là `M1_cnn`, `M2_cnn_deep`, `M3_cnn_res`, `M4_cnn_light`;
    - mỗi run lấy đúng công thức trong Ràng buộc chung.
  - **`experiments.ablations(base) -> dict[str, RunConfig]`**, khóa `A1`, `A2`, `A3`. Mỗi run chỉ đổi đúng các trường ghi dưới đây:

    | Khóa | `run_id` | Trường đổi |
    |---|---|---|
    | A1 | `A1_{arch}_nobn` | `use_bn=False` |
    | A2 | `A2_{arch}_sgd` | `optimizer="sgd"`, `lr=0.0125` |
    | A3 | `A3_{arch}_gelu` | `activation="gelu"` |

  - **`experiments.SCRATCH_ORDER = ["M1", "M2", "M3", "M4", "A1", "A2", "A3"]`.**
  - **`compare.pin_scratch_base(runs_dir, rows) -> RunConfig`:**
    - Ghi `runs/scratch_base.json`, dạng giống `tuning_base.json`.
    - Chọn bằng `pick_best` trên các row có exp thuộc `M2`, `M3`, `M4`.
    - Thiếu bất kỳ run nào trong ba run đó thì báo `RuntimeError`.
  - **`train_arch._optimizer(cfg, params) -> torch.optim.Optimizer`:**
    - `"adamw"` cho AdamW(lr, wd 1e-4);
    - `"sgd"` cho SGD(lr, momentum 0,9, wd 1e-4).
  - **CLI:** `--scratch {M1..M4}` và `--ablate {A1,A2,A3}`. Cờ `--ablate` đọc `scratch_base.json`.

- [ ] **Step 1: Viết test lỗi.**
  - **`test_scratch_registry`:** khóa và `run_id` đúng như trên. Mọi run có `(pretrained, lr, label_smoothing, epochs, patience, optimizer) == (False, 1e-3, 0.05, 30, 6, "adamw")`.
  - **`test_scratch_runs_differ_only_in_arch`:** M1–M4 giống nhau ở mọi trường, trừ `run_id` và `arch`.
  - **`test_ablations_differ_in_one_factor`:** dựa trên `SCRATCH["M3"]`, tập trường đổi của A1 là `{"use_bn"}`, của A2 là `{"optimizer", "lr"}`, của A3 là `{"activation"}`.
  - **`test_old_config_loads`:** `RunConfig(**cfg)`, với cfg là `EXPERIMENTS["E2"].to_dict()` đã bỏ 3 khóa mới, cho ra `optimizer == "adamw"`.
  - **`test_pin_scratch_base_picks_val_not_test`** (trong `test_compare.py`): trong các row giả, M3 có val cao nhất, M2 có test cao nhất. Kết quả phải là `arch == "cnn_res"`.
  - **`test_pin_scratch_base_requires_m2_m4`:** thiếu M4 thì báo `RuntimeError`.
  - **`test_train_scratch_sgd_smoke`** (trong `test_train_smoke.py`): `replace(SCRATCH["M2"], epochs=1, batch_size=2, optimizer="sgd", lr=0.0125)` chạy trên `tiny_data`. `config.json` có `"optimizer": "sgd"`, và thư mục run có `DONE`.
- [ ] **Step 2: Chạy test, xác nhận lỗi.**
  - Lệnh: `.venv/bin/python -m pytest colab/tests/test_experiments.py colab/tests/test_compare.py colab/tests/test_train_smoke.py -q`
  - Kỳ vọng: lỗi `ImportError` hoặc `AttributeError` tại `SCRATCH`, `ablations`, `pin_scratch_base`.
- [ ] **Step 3: Cài đặt.**
  - `train_arch.train` và `benchmark`:
    - gọi `build(..., use_bn=cfg.use_bn, activation=cfg.activation)`;
    - dùng `_optimizer`;
    - dùng ReduceLROnPlateau khi `cfg.arch in SCRATCH_ARCHS`.
  - `compare._order` xếp theo `PRIORITY + SCRATCH_ORDER`.
  - `main` thêm 2 cờ mới vào nhóm mutually exclusive.
- [ ] **Step 4: Chạy cả bộ test.**
  - Lệnh: `.venv/bin/python -m pytest colab/tests -q`
  - Kỳ vọng: tất cả pass.
- [ ] **Step 5: Commit** `feat(colab): scratch run registry (M1–M4, A1–A3), optimizer choice, CLI`.

### Task 3: Notebook `04_scratch`

**Files:**
- Create: `colab/notebooks/src/04_scratch.py`, rồi build ra `colab/notebooks/04_scratch.ipynb` bằng `python3 colab/tools/build_notebooks.py`
- Test: thêm `test_scratch_notebook_cells` vào `colab/tests/test_build_notebooks.py`

**Interfaces:**
- Consumes:
  - CLI `--scratch`/`--ablate` (Task 2);
  - `compare.pin_scratch_base`, `compare.collect`, `compare.write_comparison`;
  - `train_arch.benchmark`.

Các cell, theo thứ tự (chữ trong markdown viết tiếng Việt):
1. **Cell 0, 1:** chép từ `01_experiments` (chuẩn bị phiên, khôi phục data). In trạng thái từng khóa trong `SCRATCH_ORDER`.
2. **Chạy thử tốc độ:** benchmark `SCRATCH["M2"]`.
3. **M1–M4:** mỗi run một cell, kèm một câu hỏi "run này trả lời gì", lấy từ bảng trong spec.
4. **Chốt base:** `pin_scratch_base` (theo val).
5. **A1–A3:** mỗi run một cell.
6. **So sánh:** `write_comparison`, chỉ với các row có exp trong `SCRATCH_ORDER`, ghi vào `RUNS / "_scratch"`.

- [ ] **Step 1: Viết test lỗi.** Build `04_scratch.py` vào thư mục tạm. Phần nguồn của các code cell phải chứa đủ 7 chuỗi `--scratch M1` … `--scratch M4`, `--ablate A1` … `--ablate A3`. Phải có chuỗi `pin_scratch_base`. Không được có `--exp`, `--tune`, `--control`.
- [ ] **Step 2: Chạy test, xác nhận lỗi** vì thiếu file nguồn.
- [ ] **Step 3: Viết `04_scratch.py` rồi build notebook.**
- [ ] **Step 4: Chạy cả bộ test.** Kỳ vọng: tất cả pass.
- [ ] **Step 5: Commit** `feat(colab): notebook 04_scratch for self-built CNN runs`.

### Task 4: Bảng layer cho slide và tài liệu lý do

**Files:**
- Modify: `colab/tools/slide_assets.py` (`model_summary`, `hyperparams_table`, vòng lặp `archs` trong `main`)
- Create: `colab/docs/scratch-models-rationale.md`
- Modify: `colab/README.md`: thêm mục "Mạng tự xây (notebook 04)", ghi thứ tự chạy M1 → M4 → chốt base → A1–A3
- Test: `colab/tests/test_slide_assets.py`

**Interfaces:**
- Consumes: `SCRATCH_ARCHS` và `receptive_field` (Task 1); các trường `optimizer` và `activation` trong `config.json` (Task 2).
- Produces:
  - `model_summary(arch)` có thêm khóa `receptive_field`. Với arch tự xây, `frozen_trainable_params` là `None`.
  - Cột `scheduler` của `hyperparams_table` dựa trên `SCRATCH_ARCHS`.
  - Cột `optimizer` của `hyperparams_table` lấy từ config, mặc định `"AdamW"`.

- [ ] **Step 1: Viết test lỗi.**
  - **`test_summary_scratch`:** `model_summary("cnn_res")` có `total_params == 4_905_758`, `receptive_field == 140`, `frozen_trainable_params is None`, `final_feature_shape == "512×14×14"`. Viết shape đúng theo định dạng của `_shape`.
  - **`test_hyperparams_scratch_scheduler_and_optimizer`:** một `config.json` giả có arch `cnn_deep` và optimizer `sgd` cho ra cột scheduler bắt đầu bằng `ReduceLROnPlateau` và `optimizer == "SGD"`.
- [ ] **Step 2: Chạy test, xác nhận lỗi.**
- [ ] **Step 3: Cài đặt.** Trong `main`, vòng `archs` thêm 3 arch mới, để `layers_cnn_deep.csv` và các file tương tự được sinh ra.
- [ ] **Step 4: Viết `scratch-models-rationale.md`.**
  - Với mỗi mạng M1–M4, một bảng 3 cột "Quyết định | Giá trị | Lý do và bằng chứng". Các dòng gồm: số stage, số conv mỗi stage, kernel, số kênh, pooling, normalization, activation, skip hoặc depthwise, head, dropout.
  - Một bảng công thức train, lấy đúng các lý do trong spec.
  - Số tham số, MACs và vùng nhìn lấy từ `model_summary` và chạy thật trong bước này.
  - Mục "Kết quả" để chỗ trống, ghi "điền sau khi bạn chạy notebook 04". Không bịa số.
- [ ] **Step 5: Chạy cả bộ test**, cộng thêm lệnh `.venv/bin/python -c "from colab.tools.slide_assets import model_summary as m; print([m(a)['total_params'] for a in ('cnn_deep','cnn_res','cnn_light')])"`.
  - Kỳ vọng: tất cả pass, và in ra `[4729598, 4905758, 735838]`.
- [ ] **Step 6: Commit** `docs(colab): rationale for self-built CNNs; slide assets cover scratch archs`, rồi push lên `main`.

## Phán quyết đã ghi trong kế hoạch

- **lr của A2 (SGD) là 0,0125, không phải 0,05 như spec ghi.**
  - Lý do: theo quy tắc scale tuyến tính, lr 0,1 cho batch 256 tương ứng 0,1 × 32/256 = 0,0125 cho batch 32. Con số này có cơ sở để giải thích. Spec đã được sửa theo.
  - Nếu sai: A2 có thể chậm hội tụ hơn mức công bằng.
- **Dropout cố định 0,3 cho M2–M4**, không chỉnh sau khi xem M2.
  - Lý do: chỉnh theo kết quả của một mạng sẽ làm lệch phép so sánh trong bậc thang.
  - Nếu sai: hơi lệch tối ưu với một mạng.
- **Chưa làm cache ảnh 256 px.** Chỉ mở kế hoạch riêng nếu cell đo tốc độ cho thấy một run quá chậm.
