# Thử nghiệm 09: ResNet50 + Semantic FPN, pretrained COCO

Chạy mới trên máy khác môi trường lock gốc: xem
[hướng dẫn chuyển môi trường 09A](../tools/README_09_LOCAL.md).
Workflow tạo `09_semantic_fpn_coco_local`, giữ nguyên source/lock cũ và chỉ thay
môi trường trong lock mới. Không tự khởi động train.

Thử nghiệm riêng theo lựa chọn chuyển sang ResNet50 và dùng checkpoint COCO chính
thức. Không thay đổi code, data, checkpoint hay report của 06/07/08. Không tự khởi
động train khi import hoặc kiểm tra code.

## Mô hình đã tải

- Checkpoint chính thức: Detectron2 `COCO-PanopticSegmentation/panoptic_fpn_R_50_3x`,
  model id `139514569`, `model_final_c10459.pkl`, khoảng 176 MiB.
- File nằm tại `assets/model_final_c10459.pkl`. `assets/manifest.json` lưu URL gốc,
  SHA-256, MD5, mã commit nguồn và checksum các file config/code chính thức.
- MD5 của checkpoint phải bắt đầu bằng `c10459`, theo quy ước của model zoo.
- Đã lưu cả config kế thừa, defaults và source backbone/FPN/semantic head tại
  `assets/official_source`, theo cùng một commit Detectron2.
- Nguồn: [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md).
  Trọng số: CC-BY-SA-3.0. Source chính thức: Apache-2.0; bản LICENSE kèm trong assets.

Không cần cài Detectron2 hoặc tải lại dữ liệu. Implementation PyTorch trong thư mục
này nạp trực tiếp trọng số tương ứng với backbone/FPN/semantic branch từ checkpoint.

## Kiến trúc và cách chuyển trọng số

Nguồn: [Panoptic Feature Pyramid Networks, CVPR 2019, mục 3.1 và hình 3](https://arxiv.org/html/1901.02446#S3.SS1).

- ResNet50 theo MSRA: stride nằm ở conv 1x1 của bottleneck, FrozenBatchNorm2d.
  Đây là điểm khác torchvision ResNet50 mặc định (stride ở conv 3x3).
- FPN P2–P5: 256 kênh, nearest upsample, lateral sum, output conv 3x3.
- Bốn nhánh semantic: số block `[1, 1, 2, 3]`, conv 3x3 + GN32 + ReLU,
  bilinear upsample về stride 4, cộng các nhánh rồi classifier 1x1.
- Nạp đủ 302 tensor chung. Bỏ 33 tensor thuộc RPN/ROI và classifier COCO.
  Chỉ khởi tạo mới hai tensor classifier 7 lớp; không giữ classifier COCO khác nhãn.
- Đầu ra là logits 7 lớp; cross-entropy nhận logits trực tiếp, prediction lấy argmax.
- Đầu vào BGR 0–255, trừ mean `[103.530, 116.280, 123.675]`, std 1 như checkpoint.
  RGB ColorJitter được áp dụng trước bước này. Padding sau chuẩn hóa bằng 0, mask 255.

Tổng 28,424,007 tham số. Head gồm cả FPN và semantic branch có 4,969,095 tham số.
FrozenBN giữ cố định trong cả hai mode; các trọng số convolution backbone được mở
toàn bộ khi full-finetune, kể cả các stage Detectron2 thường đóng băng theo mặc định.

Đây là bản chuyển học cho semantic segmentation 7 lớp. Không chạy RPN/ROI, không
làm instance/panoptic segmentation và không tái hiện toàn bộ benchmark paper.

## Dữ liệu và cấu hình

Dùng đúng 700 train / 30 val / 30 test từ 07; reuse ảnh gốc và mask, không chia lại.
Flip 0.5 và RGB ColorJitter nhẹ như 08, native geometry, aspect-ratio buckets, batch
tối đa 8, CPU float32, seed 42. AdamW, LR head 1e-3 / backbone 1e-4, cosine,
weight decay 1e-4; tối đa 50 epoch, patience 10, min_delta 0.001 như 08.

Hai mode khởi đầu từ cùng checkpoint COCO và classifier mới cùng seed:

- A `head_only`: đóng băng ResNet50, train toàn bộ FPN + semantic branch + classifier.
- B `full_finetune`: train tất cả tham số có thể học; FrozenBN giữ cố định như trên.

So A/B trong 09 kiểm tra tác động của đóng băng. So với 08 đồng thời thay backbone,
decoder, pretraining, normalization và BN policy; không thể quy toàn bộ thay đổi điểm
cho Semantic FPN. COCO pretraining là dữ liệu ngoài bổ sung, không phải 700 ảnh duy nhất.

## Chạy trong terminal VS Code

```powershell
cd F:\resnet18_voc_seg
.\venv\Scripts\Activate.ps1
python -u .\09_semantic_fpn_coco\run.py train --mode both --seed 42
```

Lệnh chạy A rồi B tuần tự. Trước train, tự kiểm tra dữ liệu, contract tests và technical
preflight trên các ảnh native lớn. Hai model preflight cập nhật tạm rồi bỏ; không dùng
chúng khởi tạo lượt train. R50 và semantic decoder nặng hơn bản 08, nên bước này giúp
bạn quan sát thời gian và khả năng chạy trên CPU. Không tự đổi batch/ảnh khi thất bại.

Có thể chạy riêng từng mode:

```powershell
python -u .\09_semantic_fpn_coco\run.py train --mode head_only --seed 42
python -u .\09_semantic_fpn_coco\run.py train --mode full_finetune --seed 42
```

Lượt train lưu tại `runs/seed_42/<mode>`; `best.pt` được chọn theo validation mIoU,
`last.pt` để resume từ epoch hoàn chỉnh. Không nạp checkpoint 06/07/08 để resume.

```powershell
python -u .\09_semantic_fpn_coco\run.py train --mode both --seed 42 --resume
python .\09_semantic_fpn_coco\run.py status
```

Với `both --resume`, mode hoàn tất được bỏ qua, mode gián đoạn được resume; mode
chưa bắt đầu được khởi tạo mới. Giữ nguyên source/config/environment khi resume.

## Report validation và mask đè lên ảnh

Sau khi hai mode hoàn tất:

```powershell
python -u .\09_semantic_fpn_coco\run.py report --mode both
Invoke-Item .\09_semantic_fpn_coco\report\full_finetune\qualitative_val.png
```

Mỗi mode có `REPORT.md`, `comparison.json`, `learning_curves.png`,
`qualitative_val.png` và `overlays/*_overlay.png`, `*_mask.png`.
`report/ab_comparison.json` tổng hợp A/B khi cả hai hoàn tất.
Report đối chiếu với mode tương ứng của 08 nếu mode đó đã hoàn tất; khi chưa có
08 head-only, report ghi rõ không có baseline thay vì so nhầm với 07 khác augmentation.
Muốn xuất riêng mode đã xong: `report --mode full_finetune`.

## Test cuối cùng — gọi riêng sau khi chốt cấu hình

```powershell
python -u .\09_semantic_fpn_coco\run.py test --mode both
```

Lệnh lấy `best.pt` do validation chọn và đánh giá trên đúng 30 ảnh test, không train,
không chọn lại model theo test. Xuất `test/REPORT.md` và `test/<mode>/metrics.json`
với mIoU, IoU từng lớp, pixel accuracy, loss và hash checkpoint. Chạy lại cùng cấu
hình dùng kết quả đã lưu. Không dùng test để quyết định cấu hình tối ưu tiếp theo.
Nguồn ảnh bao gồm official VOC train+val, nên đây là internal test.

## Kiểm tra không train

```powershell
python .\09_semantic_fpn_coco\run.py check
```

Các check chỉ nạp trọng số và forward trên tensor nhỏ, kiểm tra chuyển trọng số bằng
công thức độc lập từ checkpoint gốc, A/B initialization, freeze/optimizer groups,
MSRA preprocessing, mask/padding, isolation và đường report/test với model giả.
Không backward, optimizer step, technical preflight hay train trên dataset.

`download_assets.py` có thể tải lại trên máy mới; file đã tồn tại được kiểm tra checksum.
`semantic_model.py` là kiến trúc + bộ chuyển tên trọng số; `semantic_data.py` là adapter
normalization; `semantic_experiment.py` cấu hình engine riêng; `semantic_report.py`
xuất validation/report/test; `run.py` là CLI.
