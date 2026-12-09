# Thử nghiệm 10: giảm riêng learning rate backbone của 09B

Lượt này thử **full-finetune**, seed 42, CPU. Thay đổi duy nhất trong cấu hình
huấn luyện so với 09B là **backbone LR từ 1e-4 xuống 3e-5**; protocol/hash/output
root được đặt riêng để không ghi đè kết quả đã chạy.

| Thành phần | Giữ nguyên từ 09B |
| --- | --- |
| Model | ResNet50 MSRA + Semantic FPN, FPN 256 kênh, semantic 128 kênh + GN32 |
| Khởi tạo | Checkpoint COCO chính thức, classifier 7 lớp mới, seed 42 |
| Data | Đúng 700 train / 30 validation / 30 internal test, ảnh native |
| Augmentation | Flip 0.5 và ColorJitter nhẹ như 08/09 |
| Loss | Cross-entropy không class weight, ignore 255 |
| Optimizer | AdamW, weight decay 1e-4; head LR 1e-3 |
| Scheduler/dừng | Cosine tối đa 50 epoch, patience 10, min_delta 0.001 |
| Precision/runtime | CPU float32, deterministic, cùng môi trường với 09 |

Không resume từ `09/best.pt` để bắt đầu thí nghiệm mới. Cả 09B và 10B phải bắt đầu
từ cùng checkpoint COCO và classifier cùng seed để so sánh tác động LR.
Không thêm scale augmentation, class weights hoặc thay kiến trúc trong lượt này.

Mốc tham chiếu 09B: val mIoU **69.11%**, best epoch 14, dừng epoch 24; sofa IoU
26.17%. Đây là validation, chưa phải điểm test. LR thấp hơn là giả thuyết cần đo,
không có bảo đảm cải thiện.

## Chạy trong terminal VS Code

Từ workspace hiện có, dùng venv đã cài:

```powershell
cd F:\resnet18_voc_seg
.\venv\Scripts\Activate.ps1
python -u .\10_semantic_fpn_low_lr\run.py train --mode full_finetune --seed 42
```

Lệnh kiểm tra contract/data rồi chạy một technical preflight batch cho B nếu chưa
có preflight hiện tại. Model preflight cập nhật tạm và bị bỏ; lượt train thật khởi
tạo lại từ COCO. Không tự chạy A, không tải lại model/data, không sửa code/lock của
06–09. Chỉ gọi `check` hoặc import module không khởi động train hay backward.

Lượt train lưu tại `runs/seed_42/full_finetune`, chọn `best.pt` theo val mIoU, giữ
`last.pt` để resume từ epoch hoàn chỉnh. Các số `train/val/best` trong epoch log là
mIoU; loss được lưu riêng trong `history.json`.

Nếu chủ động dừng, nhấn Ctrl+C một lần và đợi chương trình kết thúc trước khi tắt
máy. Sau đó resume bằng:

```powershell
python -u .\10_semantic_fpn_low_lr\run.py train --mode full_finetune --seed 42 --resume
```

Chỉ restore checkpoint của 10. Giữ nguyên code, data, config và môi trường khi
resume. Epoch đang dở sẽ chạy lại; mode đã completed không được train thêm.

## Report và ảnh predict sau train

```powershell
python -u .\10_semantic_fpn_low_lr\run.py report --mode full_finetune
Invoke-Item .\10_semantic_fpn_low_lr\report\full_finetune\qualitative_val.png
Invoke-Item .\10_semantic_fpn_low_lr\report\full_finetune\sofa_val.png
```

Report chỉ so **09B với 10B**, gồm mIoU, IoU từng lớp, loss, gap, early stopping,
curves và ảnh overlay. Cần giữ `09/runs/seed_42/full_finetune` để đọc baseline đã
train; chỉ clone Git hiện chưa có checkpoint các lượt train.

- `REPORT.md`, `comparison.json`: kết quả và hướng xử lý tiếp theo.
- `learning_curves.png`: train/validation mIoU, val loss và gap.
- `qualitative_val.png`: cùng 8 ảnh validation đầu của report 09.
- `sofa_val.png`: đủ 6 ảnh validation có ground truth sofa.
- `sofa_diagnostics.json`: confusion matrix 7x7 toàn validation, precision/recall
  sofa và TP/FP/FN từng ảnh; không phải điểm trung bình per-image thay thế mIoU.
- `overlays/*_overlay.png`, `*_mask.png`: dự đoán riêng từng ảnh được minh họa.

Predict được tạo trong lệnh report. Report dùng đúng batch padding của toàn bộ
validation rồi crop logits, đối chiếu metric với history của best epoch. Điều này
giữ ảnh minh họa nhất quán với phép đánh giá, vì GroupNorm có thể thay đổi đầu ra
khi cùng ảnh được padding vào canvas khác kích thước.

Không dùng test để quyết định LR. Sau khi chốt cấu hình, lệnh test cuối riêng là:

```powershell
python -u .\10_semantic_fpn_low_lr\run.py test --mode full_finetune
```

Test dùng best checkpoint do validation chọn, xuất `test/REPORT.md` và
`test/full_finetune/metrics.json`, không train và không chọn lại model theo test.

## Kiểm tra và phụ thuộc

```powershell
python .\10_semantic_fpn_low_lr\run.py check
python .\10_semantic_fpn_low_lr\run.py status
```

`low_lr_experiment.py` tạo một instance engine riêng từ 07 và tái sử dụng model,
preprocessing/loader của 09. Hash của 06–09 và COCO được đối chiếu với lock của 09;
mã 10 có hash riêng. Đường test cuối dùng instance riêng của evaluator 09.
Các contract tests không chạy backward/optimizer step/preflight/train thật.

Nếu validation không tốt hơn, giữ 09B làm tham chiếu. Nếu NaN/Inf, giữ bằng chứng
failed và quay về cấu hình 09B trước một thử nghiệm khác; không thay đổi lượt đang
khóa để cứu điểm. Scale jitter 0.8–1.2 là đề xuất cho lượt riêng sau đó.

Code 06–09 và các checkpoint của chúng được giữ nguyên. Hướng dẫn bàn giao đến 08
không được mở rộng phạm vi bởi thử nghiệm này. CPU/seed 42 hiện cố định để đối chiếu
với 09B; mở rộng nhiều seed/môi trường khác cần một protocol được ghi rõ.
