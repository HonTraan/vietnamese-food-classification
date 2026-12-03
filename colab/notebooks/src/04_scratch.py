# %% [markdown]
# # 04 — Mạng CNN tự xây (train từ đầu)
# Bậc thang 4 mạng do nhóm tự viết bằng `torch.nn` (`colab/scratch_models.py`), mỗi mạng sửa đúng một điểm yếu của mạng trước:
# **M1** CNN cơ bản → **M2** CNN sâu → **M3** CNN sâu + skip → **M4** CNN nhẹ (depthwise separable).
# Sau đó 3 ablation trên mạng tốt nhất trong M2–M4 (chọn theo **validation**): **A1** bỏ BatchNorm, **A2** SGD, **A3** GELU.
# - M1–M4 cùng một công thức train (AdamW lr 1e-3, label smoothing 0.05, ReduceLROnPlateau, tối đa 30 epoch, patience 6), chỉ khác kiến trúc.
# - **Chạy mọi run trên cùng máy (Mac M4).** Bị ngắt: mở lại notebook, chạy cell 0, cell 1 rồi chạy lại đúng cell đang dở.
# - Run đã xong in `SKIP ... (DONE)`, không train lại.
# - Lý do cho từng thông số: `colab/docs/scratch-models-rationale.md`.

# %% [markdown]
# ## 0. Chuẩn bị phiên
# Chạy cell này **mỗi lần mở notebook**. Trên máy: kernel `vnfood (.venv)`, GPU `mps`; kết quả ghi vào thư mục Drive (bật Drive for Desktop).

# %%
import sys
from pathlib import Path
ON_COLAB = "google.colab" in sys.modules
if ON_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    import shutil
    shutil.copytree("/content/drive/MyDrive/DL/vnfood_colab/code", "/content/vnfood", dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("data", "models"))
    REPO = Path("/content/vnfood")
else:
    REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "colab" / "session.py").is_file())
sys.path.insert(0, str(REPO))
from colab import session
env = session.start(REPO, ON_COLAB)
RUNS, MANIFEST, DEVICE = env["runs"], env["manifest"], env["device"]

# %% [markdown]
# ## 1. Khôi phục data và xem trạng thái các run

# %%
if not session.restore_data(REPO, env["data"], manifest_dst=MANIFEST):
    raise SystemExit("Chưa có data trên Drive — chạy notebook 00 trước.")
from colab.experiments import EXTENDED, SCRATCH, SCRATCH_ORDER, ablations, run_state
from colab import compare
pin = RUNS / "scratch_base.json"
for key in SCRATCH_ORDER:
    if key in SCRATCH or key in EXTENDED:
        cfg = {**SCRATCH, **EXTENDED}[key]
        print(f"{key:4s} {cfg.run_id:24s} {run_state(RUNS / cfg.run_id)}")
    elif pin.is_file():
        cfg = ablations(compare.pin_scratch_base(RUNS, []))[key]
        print(f"{key}  {cfg.run_id:24s} {run_state(RUNS / cfg.run_id)}")
    else:
        print(f"{key}  (sau khi chốt base)")

# %% [markdown]
# ### Chạy thử tốc độ (M2, mạng nặng nhất)
# Train thử 30 batch (không ghi gì vào `runs/`), ước tính thời gian mỗi epoch và mỗi run.

# %%
import json
from colab import train_arch
estimate = train_arch.benchmark(SCRATCH["M2"], json.loads(MANIFEST.read_text()), REPO)
print(f"M2 trên {estimate['device']}: {estimate['seconds_per_batch']:.2f} s/batch, "
      f"~{estimate['est_epoch_minutes']:.1f} phút/epoch, ~{estimate['est_run_hours']:.1f} giờ/run (tối đa 30 epoch)")

# %% [markdown]
# ## 2. Bậc thang M1 → M4
# ### M1 — CNN cơ bản (4 block): *mốc ban đầu, chạy lại với công thức chung (30 epoch)*

# %%
!"{sys.executable}" -m colab.train_arch --scratch M1 --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ### M1L — M1 với ngân sách 60 epoch: *train thêm thì M1 lên được bao nhiêu?*
# Giống hệt M1, chỉ đổi số epoch tối đa 30 → 60 (early stopping patience 6 vẫn bật, nên run tự dừng khi val ngừng tăng).

# %%
!"{sys.executable}" -m colab.train_arch --scratch M1L --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ### M2 — CNN sâu (5 stage × 2 conv 3×3): *thêm độ sâu, độ rộng thì có hết underfit không?*

# %%
!"{sys.executable}" -m colab.train_arch --scratch M2 --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ### M3 — CNN sâu + skip connection: *cùng độ sâu, skip giúp hội tụ nhanh hơn hay tốt hơn bao nhiêu?*

# %%
!"{sys.executable}" -m colab.train_arch --scratch M3 --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ### M4 — CNN nhẹ (depthwise separable): *ít tham số hơn khoảng 6,7 lần thì mất bao nhiêu accuracy?*

# %%
!"{sys.executable}" -m colab.train_arch --scratch M4 --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ## 3. Chốt base cho ablation
# Mạng có **validation accuracy** cao nhất trong M2–M4 (không nhìn test). Chốt một lần, lưu `runs/scratch_base.json`.

# %%
base = compare.pin_scratch_base(RUNS, compare.collect(RUNS))
print("Base cho ablation:", base.run_id)
for key, cfg in ablations(base).items():
    print(key, cfg.run_id, run_state(RUNS / cfg.run_id))

# %% [markdown]
# ## 4. Ablation (mỗi run chỉ đổi đúng một yếu tố so với base)
# ### A1 — Bỏ BatchNorm: *BatchNorm để làm gì?*

# %%
!"{sys.executable}" -m colab.train_arch --ablate A1 --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ### A2 — SGD momentum 0.9, lr 0.0125 thay AdamW: *vì sao chọn AdamW?*

# %%
!"{sys.executable}" -m colab.train_arch --ablate A2 --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ### A3 — GELU thay ReLU: *vì sao chọn ReLU?*

# %%
!"{sys.executable}" -m colab.train_arch --ablate A3 --runs-dir "{RUNS}" --manifest "{MANIFEST}"

# %% [markdown]
# ## 5. So sánh (chỉ các run M* và A*)
# Bảng và biểu đồ ghi vào `runs/_scratch/`. Sau đó chạy `bash colab/pull_results.sh` ở máy để kéo về `colab/results/`.

# %%
rows = [row for row in compare.collect(RUNS) if row["exp"] in SCRATCH_ORDER]
compare.write_comparison(rows, RUNS / "_scratch")
for row in rows:
    print(f"{row['run_id']:24s} val={row['best_val_accuracy']:.4f} test={row['test_accuracy']:.4f} "
          f"macro_f1={row['macro_f1']:.4f} params={row['params']:,} device={row['device']}")
