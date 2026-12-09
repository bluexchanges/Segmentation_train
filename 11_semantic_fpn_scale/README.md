# Thử nghiệm 11: scale augmentation trên cấu hình 09B

Lượt này dùng **ResNet50 + Semantic FPN, full-finetune, seed 42, CPU**.
Khôi phục backbone LR **1e-4** của 09B; head LR vẫn **1e-3**.
Thay đổi duy nhất về phương pháp so với 09B là thêm **random scale 0.8–1.2**
cho ảnh train và mask tương ứng. Không tiếp tục cấu hình LR thấp của bài 10.

## Cấu hình

- Tái sử dụng đúng 700 ảnh train / 30 validation / 30 internal test và COCO đã tải.
- Mỗi ảnh train lấy một hệ số uniform 0.8–1.2 riêng theo seed, epoch, image ID.
  Chiều cao và chiều rộng cùng nhân hệ số đó, chỉ làm tròn về số pixel nguyên.
- Ảnh dùng bilinear có antialias; mask dùng nearest để giữ nhãn 0–6 và ignore 255.
  Không crop, không kéo ảnh thành hình vuông. Flip và ColorJitter giữ nguyên.
- Train-eval, validation và test giữ nguyên kích thước gốc, batch/padding như 09B.
- Model, normalization BGR, CE không class weight, AdamW, cosine tối đa 50 epoch,
  patience 10 và min_delta 0.001 giữ nguyên từ 09B.
- Train thật bắt đầu lại từ COCO và classifier seed 42, **không** từ 09/best.pt.
  Như vậy có thể so tác động của scale augmentation với 09B.

Random scaling có trong quy trình Cityscapes của
[Panoptic FPN, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/papers/Kirillov_Panoptic_Feature_Pyramid_Networks_CVPR_2019_paper.pdf).
Bài báo dùng dải 0.5–2.0 kèm crop; dải nhẹ 0.8–1.2 không crop ở đây là lựa chọn
cho thí nghiệm VOC/CPU của dự án, không phải tái lập nguyên cấu hình bài báo.
Đây là giả thuyết cần kiểm chứng, chưa có kết quả bài 11.

## Chạy trong VS Code

Từ `F:\resnet18_voc_seg`, với venv hiện có:

```powershell
.\venv\Scripts\Activate.ps1
python -u .\11_semantic_fpn_scale\run.py train --mode full_finetune --seed 42
```

Lệnh train chạy contract checks rồi một preflight batch tạm ở scale 1.2x trước
khi train thật; model đã cập nhật ở preflight bị bỏ. Scale 1.2x có thể tăng số
pixel lên khoảng 44%, nên cần kiểm tra bộ nhớ thay vì tự giảm batch và làm đổi
thí nghiệm. Agent chỉ chạy checks, không chạy preflight/train thay người dùng.

Nếu bị ngắt sau một epoch đã lưu:

```powershell
python -u .\11_semantic_fpn_scale\run.py train --mode full_finetune --seed 42 --resume
```

Resume chỉ đọc checkpoint bài 11 và yêu cầu đúng source/data/config/môi trường.
Epoch đang dở sẽ chạy lại. Mode đã completed không được kéo dài bằng resume.
Nhấn Ctrl+C một lần và đợi thoát trước khi tắt máy để lock được giải phóng.

## Report, ảnh predict và test

```powershell
python -u .\11_semantic_fpn_scale\run.py report --mode full_finetune
Invoke-Item .\11_semantic_fpn_scale\report\full_finetune\learning_curves.png
Invoke-Item .\11_semantic_fpn_scale\report\full_finetune\sofa_val.png
```

Report so sánh **09B với 11B** ở best checkpoint do val mIoU chọn, gồm:

- `REPORT.md`, `comparison.json`: mIoU, IoU từng lớp, loss, gap và hướng xử lý.
- `learning_curves.png`: train/validation mIoU, validation loss và gap.
- `qualitative_val.png`: cùng tám ảnh validation đầu để đối chiếu.
- `sofa_val.png`: toàn bộ sáu ảnh validation có sofa.
- `sofa_diagnostics.json`: confusion matrix toàn validation, precision/recall
  sofa, TP/FP/FN từng ảnh. Không lấy trung bình IoU ảnh thay global mIoU.
- `overlays/`: mask nhãn và ảnh gốc có mask màu phủ lên.

Dự đoán dùng đúng batch geometry của đánh giá, crop padding rồi chấm điểm;
report kiểm tra replay metric khớp history của best epoch cho cả 09B và 11B.
Giữ checkpoint 09B để tạo so sánh. Report không chạm tập test.

Sau khi đã chốt cấu hình, chạy test cuối riêng nếu cần:

```powershell
python -u .\11_semantic_fpn_scale\run.py test --mode full_finetune
```

Đây là internal split; không phải điểm benchmark VOC chính thức.

## Vì sao chưa train riêng sofa rồi ghép?

Một model nhị phân sofa/không-sofa có thể kết hợp với model 7 lớp, nhưng phải
thiết kế ngưỡng, hiệu chỉnh điểm và quy tắc giải quyết xung đột ghế–sofa trên
validation. Ghép đè mask sofa không bảo đảm tăng mIoU và làm tăng chi phí suy luận.
Fine-tune chỉ bằng ảnh sofa còn có thể làm giảm chất lượng các lớp khác.

Nếu bài 11 vẫn bỏ sót sofa, hướng thử riêng tiếp theo là **fine-tune model 7 lớp
trên batch trộn ảnh có sofa với ảnh các lớp khác**, điều chỉnh tần suất ảnh sofa
trong train. Vẫn giữ đủ nhãn, không dùng validation/test để train, và chọn model
theo mIoU tổng thể cùng precision/recall sofa. Chưa triển khai lượt đó trong bài 11.

## Kiểm tra

```powershell
python .\11_semantic_fpn_scale\run.py check
python .\11_semantic_fpn_scale\run.py status
```

Checks kiểm tra scale/mask/void, RNG tái lập, dữ liệu held-out không resize,
config/loader/engine độc lập, report và resume dispatch bằng dữ liệu tổng hợp.
Không chạy backward, optimizer step hoặc real-model train.
Source 06–10, lock, checkpoint và báo cáo bàn giao đến 08 giữ nguyên.
Mã 11 có hash riêng và output riêng; không sửa source sau khi bắt đầu train.
