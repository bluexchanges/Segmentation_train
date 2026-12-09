# Bài 08: thử một model với weighted cross-entropy

Tiếp tục ResNet18 + FPN của bài 08. Chỉ chạy `full_finetune`, seed 42,
khởi tạo lại từ ImageNet. Giữ nguyên 700/30/30 ảnh, kích thước gốc,
ColorJitter, batch tối đa 8, LR head 1e-3 / backbone 1e-4, cosine,
tối đa 50 epoch và early stopping patience 10 / min_delta 0.001.

Chỉ đổi loss lúc train: `w[c] = clip(sqrt(median(n_train) / n_train[c]), 1/3, 3)`.
Số pixel được tính từ **train**, sau remap, bỏ qua void 255.
Loss mỗi batch bằng tổng weighted CE chia tổng trọng số của các pixel hợp lệ.
Train-eval và validation tiếp tục dùng CE không trọng số và mIoU 7 lớp.
Không dùng test để tối ưu. Chưa có kết quả huấn luyện cho biến thể này.

Thư mục này lưu lock, checkpoint, log và báo cáo riêng. Không sửa lock/kết quả
của bài 08 gốc; không tiếp tục từ checkpoint segmentation cũ. Các module 06/07/08
được kiểm tra hash và chỉ được dùng làm dependency.

## Lệnh PowerShell tại thư mục project

Môi trường `.venv` đã được tạo trên máy hiện tại. Trước khi chạy, dữ liệu cần ở
`01_raw_data/VOCdevkit/VOC2012/{JPEGImages,SegmentationClass}` và trọng số ở
`03_pretrained_weights/checkpoints/resnet18-f37072fd.pth`.

```powershell
Set-Location H:\Segmentation_train

# Đồng bộ các giới hạn dependency của project:
.\.venv\Scripts\python.exe -m pip install -r .\06_fpn_experiment\requirements.txt

# Nếu chưa có trọng số ImageNet:
New-Item -ItemType Directory -Force .\03_pretrained_weights\checkpoints | Out-Null
if (!(Test-Path .\03_pretrained_weights\checkpoints\resnet18-f37072fd.pth)) {
    Invoke-WebRequest 'https://download.pytorch.org/models/resnet18-f37072fd.pth' -OutFile .\03_pretrained_weights\checkpoints\resnet18-f37072fd.pth
}

# Kiểm tra dependency và unit test (dữ liệu giả, không train model VOC):
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe .\08_fpn_colorjitter\weighted_ce\run.py check

# Một model full-finetune, seed 42. Tự kiểm tra một batch trước khi train:
.\.venv\Scripts\python.exe -u .\08_fpn_colorjitter\weighted_ce\run.py train --threads 8
```

Nếu dữ liệu/trọng số nằm nơi khác, dùng đường dẫn thực tế:

```powershell
.\.venv\Scripts\python.exe -u .\08_fpn_colorjitter\weighted_ce\run.py train --threads 8 --voc-root 'D:\VOCdevkit\VOC2012' --weights 'D:\weights\resnet18-f37072fd.pth'
```

Lệnh `train` tự tạo báo cáo sau khi hoàn tất. Có thể chạy lại riêng:

```powershell
.\.venv\Scripts\python.exe .\08_fpn_colorjitter\weighted_ce\run.py status
.\.venv\Scripts\python.exe .\08_fpn_colorjitter\weighted_ce\run.py report --threads 8
```

Báo cáo tại `report/full_finetune/REPORT.md`, `comparison.json`,
`learning_curves.png` và `qualitative_val.png` bên trong thư mục này.
Mốc so sánh là metadata của bài 08 gốc: validation mIoU **58.53%**, best epoch 14.
Môi trường hiện tại khác môi trường máy cũ, nên so sánh này có thêm yếu tố môi trường.

Sau Ctrl+C, resume từ epoch hoàn chỉnh gần nhất:

```powershell
.\.venv\Scripts\python.exe -u .\08_fpn_colorjitter\weighted_ce\run.py train --threads 8 --resume
```

Giữ nguyên số threads, môi trường, source và đường dẫn assets khi resume/report.
Nếu dùng đường dẫn ngoài, truyền lại `--voc-root` và `--weights`.
Không tự xoá process.lock khi còn tiến trình train đang chạy.
Không import module nào tự bắt đầu huấn luyện.
