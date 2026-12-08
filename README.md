# Semantic Segmentation Experiments

**Bàn giao công việc đến bản 08:** xem [README_BAN_GIAO.md](README_BAN_GIAO.md).
Báo cáo phân biệt kết quả validation/test, các việc đã làm và còn lại; **08 chỉ
hoàn tất full-finetune (B), head-only (A) chưa train**.

Thí nghiệm semantic segmentation trên PASCAL VOC 2012 với 7 lớp: background,
bottle, chair, dining table, potted plant, sofa và TV/monitor.

So sánh hai chế độ:

- **Head-only:** đóng băng backbone, train FPN và segmentation head.
- **Full-finetune:** fine-tune toàn bộ tham số có thể học của mô hình.

## Cấu trúc

| Thư mục | Nội dung |
| --- | --- |
| `01_raw_data` | Đúng 760 ảnh gốc + mask của các split thí nghiệm, không phải toàn bộ VOC |
| `02_filtered_dataset_200` | Bộ 200 ảnh đã lọc cho demo ban đầu và ảnh preview |
| `04_scripts` | Code demo ban đầu |
| `06_fpn_experiment` | ResNet18 + FPN, baseline nhiều seed |
| `07_fpn_expanded` | 700 ảnh train, giữ kích thước gốc |
| `08_fpn_colorjitter` | Thêm RGB ColorJitter nhẹ, giữ kiến trúc ResNet18 |
| `09_semantic_fpn_coco` | ResNet50 + Semantic FPN, chuyển học từ checkpoint COCO chính thức |

[Spec](<Spec Semantic Segmentation với ResNet18 (PASCAL VOC 2012).md>) và
[task triển khai](TASKS.md) mô tả baseline ban đầu. Các thử nghiệm mở rộng có
README riêng ghi thay đổi so với baseline.

## Dữ liệu và trọng số

Repo lưu code, data được chọn cho thí nghiệm, split/manifest, tài liệu và báo cáo/ảnh
kết quả và trọng số pretrained ResNet18. Không lưu venv, toàn bộ VOC gốc,
checkpoint của các lượt train hoặc trạng thái train đang chạy.

- Đã kèm đúng 700 ảnh train / 30 validation / 30 test của các thử nghiệm 07–09 ở
  `01_raw_data/VOCdevkit/VOC2012/JPEGImages` và `SegmentationClass`, giữ nguyên
  byte ảnh/mask. Bộ 200 ảnh của thử nghiệm 06 cũng nằm trong 760 ảnh này.
- [`01_raw_data/subset_manifest.json`](01_raw_data/subset_manifest.json) ghi rõ
  danh sách, nguồn và SHA-256 của từng ảnh/mask. Không cần tải lại toàn bộ VOC để
  dùng các split đã chuẩn bị. Xem [phạm vi dữ liệu](01_raw_data/README.md).
- `ImageSets/Segmentation` giữ các danh sách official gốc để đối chiếu hash; repo
  chỉ có ảnh của subset. Nếu muốn quét toàn bộ VOC hoặc chia lại dữ liệu từ đầu,
  cần chuẩn bị đầy đủ VOC trước.
- Bộ demo cũ ở `02_filtered_dataset_200/train`, `val` và `preview` được đưa lên
  riêng để code `04_scripts` có thể đọc đúng dữ liệu đã lọc.
- Đã kèm [trọng số pretrained ResNet18](03_pretrained_weights/checkpoints/resnet18-f37072fd.pth)
  cho các thử nghiệm 06–08, khoảng 44.66 MiB, từ
  [torchvision](https://download.pytorch.org/models/resnet18-f37072fd.pth).
  File giữ nguyên byte và khớp SHA-256 đã khóa trong các thí nghiệm.
- Thử nghiệm 09 có script tải checkpoint COCO và snapshot source/config chính thức:

```powershell
python .\09_semantic_fpn_coco\download_assets.py
```

Các split và manifest giữ nguyên để có thể đối chiếu thí nghiệm. Lock/config nguồn
được lưu như bằng chứng của các lượt đã chạy; pipeline kiểm tra hash dữ liệu,
trọng số, code và môi trường trước khi train/resume. Không sửa hoặc xóa lock của
một lượt đã chạy để tiếp tục bằng cấu hình khác.

## Chạy thử nghiệm 09

Dùng Python có PyTorch/torchvision và các dependency trong
[`06_fpn_experiment/requirements.txt`](06_fpn_experiment/requirements.txt).
Hướng dẫn chi tiết ở [README thử nghiệm 09](09_semantic_fpn_coco/README.md).

```powershell
# Tại thư mục repo, sau khi kích hoạt venv và chuẩn bị data/trọng số:
python -u .\09_semantic_fpn_coco\run.py check
python -u .\09_semantic_fpn_coco\run.py train --mode both --seed 42
python -u .\09_semantic_fpn_coco\run.py report --mode both
```

Lệnh train chạy head-only rồi full-finetune tuần tự trên CPU. Có preflight,
checkpoint và early stopping. Đầu ra mới lưu dưới thư mục thử nghiệm tương ứng.

Sau khi chốt cấu hình, đánh giá test cuối bằng lệnh riêng:

```powershell
python -u .\09_semantic_fpn_coco\run.py test --mode both
```

Validation dùng chọn checkpoint và cấu hình. Test dùng đánh giá cuối, không dùng
để tối ưu tiếp. Thử nghiệm 07–09 dùng 700 train / 30 validation / 30 internal test;
nguồn ảnh gồm official VOC train+val, nên đây không phải official VOC validation benchmark.

So sánh A/B trong 09 dùng cùng khởi tạo COCO. So với 08 đồng thời thay backbone,
decoder, pretraining, normalization và BN policy, nên không thể quy toàn bộ thay
đổi điểm cho riêng decoder.

## Nguồn mô hình

- [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144).
- [Panoptic Feature Pyramid Networks / Semantic FPN](https://arxiv.org/abs/1901.02446).
- [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md).

Trọng số Detectron2 tải qua model zoo dùng CC-BY-SA-3.0; source chính thức đi kèm
giữ giấy phép Apache-2.0 tại `09_semantic_fpn_coco/assets/official_source/LICENSE`.
