# Tài liệu giải thích project: kế hoạch thực hiện

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans (inline). Steps use checkbox (`- [ ]`) syntax.

**Goal:** Viết `colab/docs/giai-thich-project.md`, đi theo thứ tự slide, giải thích dữ liệu → M1–M4 → train → kết quả. Mỗi mục có lời giải thích, công thức, ví dụ số và code.

**Architecture:** Một script tạm ở scratchpad tính mọi con số (kích thước tensor, số tham số, ví dụ số) từ code thật rồi in ra JSON/Markdown. Tài liệu chỉ dùng số lấy từ output đó. Một script kiểm tra đối chiếu số trong tài liệu với output và kiểm tra các link `file:dòng` còn đúng.

**Tech Stack:** Python `.venv`, torch (CPU), Markdown + LaTeX `$...$` (GitHub).

**Spec:** `colab/docs/2026-12-06-explainer-doc-design.md`

## Global Constraints
- Tiếng Việt; giữ thuật ngữ slide dùng ("stage", "skip", "depthwise").
- Mỗi khái niệm ≤ ~15 dòng chữ (không tính bảng/code).
- Chỉ ghi vào `colab/`. Không train, không chạy notebook.
- Mọi số liệu lấy từ code chạy thật hoặc từ `colab/results/*/metrics.json`, `src/data_cleaning.py` output đã có.

## Review Focus
1. Bảng kích thước tensor lệch với `torch` forward thật (đặc biệt M3/M4 skip 1×1 và stride).
2. Số tham số mỗi lớp cộng lại không ra tổng 397.086 / 4.729.598 / 4.905.758 / 735.838.
3. Link `file:dòng` trỏ sai dòng.
4. Thứ tự mục không khớp `colab/slides/deck.json` / số slide sai.
5. M1 thật dùng kênh 32→256 và Dropout 0.4 (`src/cnn_baseline.py`), khác M2–M4 (32→512, Dropout 0.3); không được nhầm.

---

### Task 1: Script số liệu
**Files:** Create `<scratchpad>/explain/facts.py`
- [ ] Với mỗi M1–M4 (`colab.models_zoo.build`): forward hook lên mọi module lá trên tensor `1×3×224×224`, ghi tên, loại, shape ra, số tham số. Kiểm `sum == tổng` của model; in bảng Markdown.
- [ ] Ví dụ số nhỏ, seed cố định: conv 3×3 trên ảnh 5×5 một kênh; ReLU; MaxPool 2×2; BN trên 4 giá trị; GAP; softmax + cross-entropy có/không label smoothing 0.05 với 3 lớp; dHash trên ảnh xám 9×8; Hamming giữa 2 hash; F1 trên ví dụ 2 lớp.
- [ ] Chạy: `.venv/bin/python <scratchpad>/explain/facts.py > <scratchpad>/explain/facts.md`. Expected: không assert lỗi.

### Task 2: Viết tài liệu
**Files:** Create `colab/docs/giai-thich-project.md`
- [ ] Mục lục; mục 0 "Code ở đâu" (bảng file → việc + lệnh chạy).
- [ ] Theo thứ tự `deck.json`: dataset/vấn đề → làm sạch (SHA-256, dHash, BK-tree, union-find, stratified) → tiền xử lý/augmentation (đọc `colab/train_arch.py`, `src/dataset.py`) → M1 (giải thích đầy đủ Conv, BN, ReLU, MaxPool, GAP, Dropout, Linear + bảng shape) → train (softmax, CE+LS, AdamW, ReduceLROnPlateau, early stopping) → M2 (2 conv/stage, receptive field) → M3 (skip) → M4 (depthwise/pointwise, tham số) → kết quả (accuracy, F1, macro-F1, confusion) → kết luận.
- [ ] Mỗi mục ghi "Slide N".

### Task 3: Kiểm tra + README + commit
**Files:** Create `<scratchpad>/explain/check.py`; Modify `colab/README.md`
- [ ] `check.py`: mọi link `path:line` tồn tại và dòng đó chứa từ khoá mong đợi; các tổng tham số và shape cuối trong tài liệu khớp `facts.md`. Expected: `OK`.
- [ ] Thêm một dòng link trong `colab/README.md` (mục "Mạng tự xây").
- [ ] Commit `docs(colab): giải thích project theo slide`. Push chỉ khi người dùng đồng ý.
