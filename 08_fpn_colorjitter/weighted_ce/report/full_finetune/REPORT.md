# Bài 08: một model full-finetune với weighted CE

ResNet18 + FPN, seed 42, 700 ảnh train / 30 validation cố định, kích thước gốc và ColorJitter giữ nguyên.
Chỉ đổi loss lúc train; train-eval và validation dùng CE không trọng số, mIoU giữ nguyên. Không đánh giá test.

| Chỉ số | 08 gốc | 08 weighted CE |
| --- | --- | --- |
| Best validation mIoU | 58.53% | 58.83% |
| Best epoch | 14 | 34 |
| Train-val gap | 0.3016 | 0.3502 |

Chênh lệch: +0.31 điểm phần trăm. Dừng: early_stopping, 44 epoch.

| Lớp | IoU 08 gốc | IoU weighted CE | Delta (pp) |
| --- | --- | --- | --- |
| Background | 86.67% | 86.86% | +0.19 |
| Bottle | 75.07% | 71.15% | -3.92 |
| Chair | 31.51% | 27.07% | -4.44 |
| Dining table | 65.40% | 65.30% | -0.10 |
| Potted plant | 62.32% | 65.16% | +2.85 |
| Sofa | 24.51% | 26.60% | +2.09 |
| TV/Monitor | 64.23% | 69.70% | +5.47 |

Weighted CE tăng validation mIoU ở seed này.
Đây là kết quả một seed trên 30 ảnh validation nội bộ; chưa đủ kết luận cải thiện tổng quát.
Mốc 08 lấy từ metadata báo cáo đã lưu; môi trường máy hiện tại được ghi riêng trong config.

![Learning curves](learning_curves.png)

![Validation](qualitative_val.png)
