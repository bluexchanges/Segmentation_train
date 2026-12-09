# Validation fwIoU và instance-normalized IoU

Đánh giá best checkpoint **09B và 10B**, seed 42, cùng 30 ảnh validation.
Không train, không dùng test, không sửa source/lock của các thí nghiệm.

```powershell
python .\outputs\extra_metrics\test_metrics.py
python -u .\outputs\extra_metrics\evaluate.py
```

Kết quả: `validation_metrics.json`. Script xác minh source/data/checkpoint theo
lock và replay mIoU/loss khớp history trước khi tính thêm metric.

## Định nghĩa

- **mIoU:** trung bình IoU 7 lớp, bao gồm nền, như các báo cáo trước.
- **fwIoU:** tổng `tần suất pixel ground truth lớp c × IoU lớp c`, đủ 7 lớp.
  Tần suất được tính trên toàn validation sau khi bỏ nhãn ignore 255.
- **iIoU:** áp dụng định nghĩa instance-normalized IoU cho semantic labeling
  của Cityscapes: `iTP / (iTP + FP + iFN)` theo từng lớp. Đóng góp pixel TP và FN
  của mỗi instance có trọng số `diện tích instance trung bình của lớp / diện
  tích instance hiện tại`; FP vẫn là số pixel không có trọng số.
- Mean iIoU ở đây chỉ trung bình **6 lớp vật thể**, bỏ nền vì nền không có
  instance ID. Không so hai giá trị mean 6 lớp và mean 7 lớp như cùng một metric.

Do dự án dùng VOC, diện tích trung bình được ước lượng từ **700 ảnh TRAIN**,
không dùng validation/test để đặt thống kê chuẩn hóa. Mask instance lấy từ
`SegmentationObject`, lớp tương ứng từ `SegmentationClass`; vùng ignore 255
không chấm điểm. Cặp mask phải khớp kích thước, mọi pixel foreground phải có
instance ID hợp lệ và mỗi instance phải thuộc đúng một lớp.

Đây là **bản áp dụng định nghĩa Cityscapes cho subset VOC của dự án**, không phải
điểm iIoU benchmark Cityscapes/VOC chính thức. Nó chấm semantic predictions với
ground-truth instances, không yêu cầu mô hình dự đoán ID từng instance và không
đo khả năng tách hai vật thể cùng lớp. Không phải mask AP hay IoU ghép cặp từng
mask của một mô hình instance segmentation.

JSON lưu diện tích/số instance theo lớp, hash mask instance train/validation,
hash evaluator và checkpoint để có thể đối chiếu. Các báo cáo cũ giữ nguyên.

## Nguồn

- [FCN, CVPR 2015 — Metrics](https://openaccess.thecvf.com/content_cvpr_2015/papers/Long_Fully_Convolutional_Networks_2015_CVPR_paper.pdf#page=7)
- [Cityscapes — Pixel-Level Semantic Labeling, iIoU](https://www.cityscapes-dataset.com/benchmarks/)
