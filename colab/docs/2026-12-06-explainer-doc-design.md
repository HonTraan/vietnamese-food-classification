# Tài liệu giải thích project theo slide: thiết kế

## Mục đích
Giúp Thanh, Hoàng và Quân hiểu toàn bộ project (làm sạch dữ liệu → M1–M4 → train → kết quả) đủ để thuyết trình và trả lời câu hỏi của thầy: *"cái này làm gì, công thức gì, code ở đâu"*.

## Mục tiêu
- Đi **theo đúng thứ tự slide** (`colab/slides/deck.json`). Mỗi mục ghi rõ "Slide N" để đối chiếu.
- Mỗi khái niệm gồm 4 phần ngắn:
  1. Nó làm gì, nói bằng 1–2 câu thường.
  2. Công thức (LaTeX, GitHub hiển thị được).
  3. Ví dụ số nhỏ.
  4. Đoạn code thật trong repo, kèm link `file:dòng`.
- Mỗi mạng M1–M4 có **bảng kích thước tensor** đi qua từng lớp, từ `3×224×224` đến `30`. Bảng giải thích từng con số (3 = kênh RGB, 224 = cao/rộng pixel, 32 = số filter…) và số tham số của từng lớp.
- Phần làm sạch dữ liệu giải thích SHA-256, dHash (có ví dụ ảnh 9×8 nhỏ), khoảng cách Hamming, BK-tree, union-find, chia stratified 70/15/15. Có số liệu thật: 25.136 → 250 ảnh bị bỏ, 52 ảnh trùng khác nhãn.
- Phần train giải thích: softmax, cross-entropy + label smoothing, AdamW, ReduceLROnPlateau, early stopping, augmentation.
- Phần đánh giá giải thích: accuracy, precision/recall/F1, macro-F1, confusion matrix.
- Có mục **"Code train ở đâu"**: bảng file → việc nó làm, và lệnh chạy.

## Không làm
- Không viết lại slide, không giải thích phần pretrained hay ablation A1–A3 (đã bỏ khỏi slide).
- Không sửa code, notebook hay slide.

## Không được xảy ra
- Số trong ví dụ hoặc trong bảng kích thước không khớp với code. **Mọi kích thước, số tham số và ví dụ số đều được tính bằng cách chạy code thật** trên tensor nhỏ (script tạm ở scratchpad), không tự nghĩ ra.
- Viết dài dòng. Mỗi khái niệm khoảng ≤ 15 dòng chữ, không tính bảng và code.

## Ràng buộc
- Tiếng Việt. Thuật ngữ giữ tiếng Anh khi slide dùng tiếng Anh ("stage", "skip", "depthwise").
- Chỉ ghi vào `colab/`. Không sửa `src/`, `app.py`, README gốc, `outputs/`, `tests/`, `models/`.
- Không chạy notebook hay train. Chỉ chạy forward trên tensor ngẫu nhiên để lấy kích thước.

## Cách làm (đã chọn: A)
- **A. Một file Markdown trong repo (đã chọn).** Đi cùng code, link bấm được tới dòng code, GitHub hiển thị công thức, cả nhóm `git pull` là đọc được.
- B. Claude Docs: tiện comment nhưng tách khỏi repo, link code không mở được.
- C. Trang web có hình: trực quan nhưng khó sửa, trùng với slide, tốn công.

## Quyết định của người viết (sửa được)
- File: `colab/docs/giai-thich-project.md`, một file duy nhất, có mục lục.
- Khái niệm dùng chung (Conv, BN, ReLU, MaxPool…) giải thích đầy đủ **một lần** ở M1. M2–M4 chỉ giải thích phần mới: 2 conv/stage và receptive field (M2), skip connection (M3), depthwise + pointwise (M4), rồi tham chiếu ngược lại.
- Bảng kích thước tensor ghi theo **một ảnh** (bỏ chiều batch 32), có chú thích "thực tế là 32×… khi train".
- Thêm link tới tài liệu này trong `colab/README.md`.
