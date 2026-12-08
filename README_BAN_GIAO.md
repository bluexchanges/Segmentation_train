# Báo cáo bàn giao công việc đến thử nghiệm 08

**Ngày cập nhật:** 09/12/2026, múi giờ Asia/Bangkok.  
**Phạm vi:** demo ban đầu và các thử nghiệm `06`, `07`, `08`.  
**Workspace đang dùng:** `F:\resnet18_voc_seg`.  
**Repository:** [bluexchanges/Segmentation_train](https://github.com/bluexchanges/Segmentation_train), nhánh `main`.

**Trạng thái cần nhớ:** 06 đã hoàn thành 6 lượt và có kết quả test; 07 đã hoàn thành
A/B seed 42 và có report validation; **08 chỉ hoàn thành B — full-finetune, A —
head-only chưa train**. Chưa có kết quả test của 07/08 trong các report đã bàn giao.

## 1. Mục tiêu và quy ước

Bài toán là semantic segmentation trên PASCAL VOC 2012: gán nhãn lớp cho mỗi pixel,
với 6 lớp đồ vật và background. So sánh hai cách train cùng kiến trúc:

- **A — `head_only`:** đóng băng backbone pretrained; train toàn bộ FPN/head.
- **B — `full_finetune`:** train backbone và FPN/head. Với 06–08, BatchNorm backbone
  được cập nhật trong chế độ train của B; backbone luôn eval trong A. Khi đánh giá,
  toàn bộ model ở eval.

Mục tiêu là so sánh tác động của việc đóng băng, không mặc định full-finetune phải
thắng. Hai mode của mỗi cặp phải có cùng split, augmentation, seed khởi tạo và các
cấu hình còn lại. Không so 07A với 08B rồi kết luận tác động riêng của đóng băng,
vì hai bản khác augmentation.

Nguồn yêu cầu baseline: [Spec Semantic Segmentation với ResNet18](<Spec Semantic Segmentation với ResNet18 (PASCAL VOC 2012).md>).
Code demo được giữ riêng; spec là chuẩn cho baseline 06. Các thay đổi mở rộng được
lưu thành thư mục 07/08, không ghi đè kết quả baseline. Head đơn giản không có skip
connection đã được hoãn, chưa triển khai thành thí nghiệm đối chứng.

## 2. Các công việc đã thực hiện

| Công việc | Kết quả đã có |
| --- | --- |
| Làm rõ spec | Chốt 7 lớp, data split, quota mỗi lớp, hai mode, optimizer, metric, early stopping và quy tắc khi B bất ổn |
| Phân rã công việc | Có [TASKS.md](TASKS.md) và hợp đồng kiểm tra trong `06_fpn_experiment/checks` |
| Viết pipeline độc lập với demo | Có dataset/remap, transform, ResNet18-FPN, train/evaluate, checkpoint/resume và report |
| Tái lập | Seed cho model, thứ tự mẫu và augmentation; lưu cấu hình, RNG, hash nguồn/data/pretrained |
| Kiểm tra | Có kiểm tra logic, metric, split, geometry, freeze/optimizer, checkpoint, report và augmentation |
| Chạy baseline 06 | Đủ 2 mode × 3 seed 42/43/44, có test mIoU và kết quả tổng hợp |
| Mở rộng 07 | Dùng 700 ảnh train thật, giữ ảnh gốc, cố định val/test; hoàn thành A/B seed 42 |
| Xuất ảnh dự đoán | Có raw mask, mask màu và overlay trực tiếp lên ảnh để xem kết quả |
| Thử ColorJitter 08 | Triển khai riêng, chỉ chạy xong B seed 42; đã phân tích hiệu quả trên validation |
| Đưa lên GitHub | Có code, spec, split/manifest, report/ảnh, data đã chọn, bộ demo 200 ảnh và pretrained ResNet18 |

`TASKS.md` là checklist triển khai ban đầu và còn nhiều ô chưa đồng bộ với tiến độ
thực tế. Không dùng riêng trạng thái các ô đó để kết luận thí nghiệm chưa chạy;
đối chiếu số liệu trong báo cáo này, `results/*.json` và các `status.json` local.

## 3. Dữ liệu và nhãn

### 3.1. Mapping lớp

| ID dùng trong model | Lớp | ID VOC gốc |
| --- | --- | --- |
| 0 | Background | 0 và các lớp không thuộc 6 lớp mục tiêu |
| 1 | Bottle | 5 |
| 2 | Chair | 9 |
| 3 | Dining table | 11 |
| 4 | Potted plant | 16 |
| 5 | Sofa | 18 |
| 6 | TV/Monitor | 20 |
| 255 | Void/ignore | 255 |

Giữ 255 khi remap, không đổi thành background. Padding mask cũng dùng 255 và được
bỏ qua trong loss/metric. Raw mask chứa ID 0–6 thường nhìn gần như đen khi mở;
để xem kết quả trên ảnh, mở file `*_overlay.png`. Màu magenta trong ground truth
overlay biểu diễn vùng ignore, không phải lớp thứ tám.

### 3.2. Các bộ dữ liệu

| Bộ | Train | Validation | Test | Ghi chú |
| --- | ---: | ---: | ---: | --- |
| Demo `02_filtered_dataset_200` | 160 | 40 | Không có test riêng trong bộ demo | Dùng cho `04_scripts`, không phải split baseline 06 |
| Baseline 06 | 140 | 30 | 30 | 200 ảnh lấy từ official VOC Segmentation train |
| Mở rộng 07 và ColorJitter 08 | 700 | 30 | 30 | Giữ nguyên 60 ID val/test của 06 và giữ 140 ID train cũ |

Baseline 06 có quota tối thiểu theo từng lớp đồ vật: **20 ảnh train, 5 validation,
4 test**. Split được chọn có ràng buộc; không phải random split không kiểm tra lớp.

Bản mở rộng có 772 ảnh đủ điều kiện trong official train+val, còn 712 ứng viên
sau khi loại 60 ID heldout; chọn 700 ảnh train. Đã kiểm tra ID và hash nội dung để
tránh trùng train với heldout. Bộ 760 ảnh đã đưa lên Git gồm đúng 700/30/30, cũng
bao gồm toàn bộ 200 ảnh của baseline 06.

**Giới hạn đánh giá:** từ 07 trở đi, nguồn ảnh train bao gồm official VOC val. Vì vậy
30 val và 30 test trong project là **internal split**; không gọi kết quả này là
official VOC validation benchmark.

Các danh sách chuẩn và checksum:

- [Split baseline 06](06_fpn_experiment/splits/prepared.json).
- [Split mở rộng 07, dùng chung cho 08](07_fpn_expanded/splits/prepared.json).
- [Manifest 760 ảnh được đưa lên Git](01_raw_data/subset_manifest.json).
- [Phạm vi dữ liệu trong repo](01_raw_data/README.md).

Ảnh JPEG và mask PNG gốc trong Git giữ nguyên byte, kích thước và hệ nhãn VOC;
remap/augmentation thực hiện khi đọc. `ImageSets/Segmentation` giữ danh sách
official gốc để đối chiếu hash, có thể liệt kê ảnh không nằm trong subset đã upload.
Không xóa các split/manifest để chạy quét/chia lại từ subset không đầy đủ.

## 4. Kiến trúc và cấu hình đã dùng

### 4.1. Model chung của 06–08

ResNet18 pretrained ImageNet V1, lấy feature từ `layer1` đến `layer4`, stride tương
ứng 4/8/16/32. Head dùng lateral conv 1×1 đưa về 128 kênh, top-down bilinear
upsample rồi cộng skip, conv 3×3 + BatchNorm + ReLU, dropout 0.1, classifier 1×1
ra 7 lớp và nội suy logits về kích thước đầu vào.

Đây là decoder dựa trên FPN được đơn giản hóa cho project. Không mô tả nó là bản
tái hiện đầy đủ semantic head của bài Semantic FPN năm 2019.

- Tổng tham số: **11.743.943**.
- A train **567.431** tham số của FPN/head.
- B train **11.743.943** tham số.
- [Model source](06_fpn_experiment/src/fpn_experiment/model.py).

### 4.2. Cấu hình train

| Thành phần | Cấu hình |
| --- | --- |
| Optimizer | AdamW, weight decay `1e-4`, betas `(0.9, 0.999)` |
| Learning rate | Head `1e-3`, backbone B `1e-4` |
| Scheduler | Cosine, tối đa 50 epoch, eta_min 0 |
| Loss | Cross-entropy, không class weight, bỏ qua nhãn 255 |
| Precision | Float32, không AMP |
| Batch | 8; 07/08 dùng aspect-ratio buckets, batch cuối được giữ |
| Early stopping | Patience 10, min_delta `0.001` theo validation mIoU |
| Khởi tạo | Mỗi lượt khởi tạo lại từ cùng pretrained và head cùng seed; không tiếp tục segmentation checkpoint của bản trước |

`best.pt` lưu mỗi khi val mIoU cao hơn raw best. Patience chỉ reset khi vượt mốc
significant best hơn 0.001. Do đó một epoch tăng rất nhỏ vẫn có thể được lưu làm
best nhưng không reset patience. Không sửa quy tắc này chỉ vì best epoch gần epoch dừng.

Khi B dao động nhưng số vẫn hữu hạn, giữ cấu hình ban đầu và theo early stopping.
Nếu loss/gradient/parameter có NaN/Inf thì đánh dấu failed, giữ bằng chứng để chẩn
đoán; không dùng một lượt đã đổi LR/BN để thay thế kết quả baseline ban đầu.

### 4.3. Khác nhau giữa các phiên bản

| Bản | Geometry/augmentation | Phần thay đổi so với bản trước |
| --- | --- | --- |
| 06 | Đầu vào 320×320; augmentation theo spec gồm scale/crop/flip | Baseline gốc |
| 07 | Giữ pixel/kích thước/aspect ratio gốc; pad theo batch lên bội 32; flip 0.5 | Tăng data và đổi geometry/augmentation cùng lúc |
| 08 | Geometry như 07; flip 0.5 + RGB ColorJitter nhẹ | Chỉ thêm augmentation màu so với 07 |

ColorJitter 08 áp dụng với xác suất 0.5: brightness/contrast factor trong
`[0.85, 1.15]`, saturation `[0.90, 1.10]`, không đổi hue. Quyết định dựa trên
seed/epoch/image ID, độc lập với RNG flip. Train-eval, validation và test không jitter.
Padding ảnh sau normalization bằng 0; loại padding trước tính metric native.

Không quy toàn bộ cải thiện 06→07 cho tăng data, vì còn đổi geometry và augmentation.
So sánh 07B→08B cô lập tốt hơn thay đổi ColorJitter trong cặp seed 42 đã chạy.

## 5. Cách đọc metric và chọn checkpoint

**Metric kết quả cuối:** test mIoU 7 lớp. **Metric chọn epoch:** validation mIoU.

```text
IoU_c = TP_c / (TP_c + FP_c + FN_c)
mIoU  = trung bình IoU của cả 7 lớp, có background
```

Cộng confusion matrix trên toàn bộ split rồi tính IoU; không lấy trung bình mIoU
của từng ảnh hoặc batch. Bỏ pixel có ground truth 255. Nếu một lớp có union bằng 0
trên toàn split, mIoU 7 lớp được đánh dấu không hợp lệ, không âm thầm bỏ lớp.
Loss được tổng hợp theo tổng số pixel hợp lệ.

| Trường/log | Ý nghĩa | Chiều tốt |
| --- | --- | --- |
| `train` / `train_eval_miou` | Train mIoU khi đánh giá không augmentation | Cao hơn |
| `val` / `val_miou` | Validation mIoU | Cao hơn |
| `best` | Val mIoU tốt nhất từng đạt | Cao hơn |
| `train_aug_loss` | Loss khi train có augmentation | Thấp hơn |
| `train_eval_loss`, `val_loss` | Loss trên ảnh không augmentation | Thấp hơn |
| `train_val_gap` | Train-eval mIoU trừ val mIoU, tại cùng epoch | Dùng chẩn đoán overfit |

`val=0.5853` nghĩa là mIoU khoảng 58,53%, không phải 58,53% tổng pixel đúng.
Pixel accuracy là metric khác. Raw mask và overlay chỉ giúp quan sát; kết luận
định lượng phải dựa trên metric toàn split.

## 6. Kết quả đã xác minh

### 6.1. Baseline 06 — đủ 6 lượt, đã đánh giá test

Nguồn: [results/test_results.json](06_fpn_experiment/results/test_results.json).
Val là điểm tốt nhất dùng chọn checkpoint; test được đo từ checkpoint đó.

| Seed | Val A | Val B | Test A | Test B | Test B − A (điểm %) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 42 | 43,27% | 42,43% | 35,40% | 36,77% | +1,38 |
| 43 | 44,46% | 44,13% | 34,27% | 34,18% | −0,09 |
| 44 | 42,91% | 46,88% | 36,56% | 33,75% | −2,81 |

Trung bình ± độ lệch chuẩn mẫu qua 3 seed:

- Test A: **35,41% ± 1,14 điểm %**.
- Test B: **34,90% ± 1,64 điểm %**.
- Chênh lệch theo cặp B − A: **−0,51 ± 2,12 điểm %**.

Kết luận baseline: **chưa thấy ưu thế nhất quán của full-finetune**; dấu chênh lệch
thay đổi theo seed. Không khẳng định ý nghĩa thống kê hoặc khả năng tổng quát toàn VOC
từ 3 seed trên một split nhỏ. Lớp chair là ca yếu nổi bật, gồm IoU test bằng 0 ở A.

### 6.2. Bản 07 — 700 ảnh, native geometry, đủ A/B seed 42

Nguồn: [report 07](07_fpn_expanded/report/REPORT.md) và
[comparison.json](07_fpn_expanded/report/comparison.json).

| Mode | Best val mIoU | Best epoch | Dừng ở epoch | Gap tại best |
| --- | ---: | ---: | ---: | ---: |
| A — head-only | 52,48% | 14 | 24 | 16,97 điểm % |
| B — full-finetune | 55,92% | 15 | 16 | 35,59 điểm % |

Hai lượt completed, dừng theo early stopping. B cao hơn A **3,44 điểm % trên
validation của seed 42**, nhưng gap lớn hơn. Report này là validation-only;
không ghi các số trên thành test mIoU. Chưa có test 07 trong artifact được bàn giao.

### 6.3. Bản 08 — chỉ B đã train, A chưa train

Nguồn: [report 08B](08_fpn_colorjitter/report/full_finetune/REPORT.md) và
[comparison.json](08_fpn_colorjitter/report/full_finetune/comparison.json).

| Lượt | Trạng thái | Best val mIoU | Best epoch | Dừng ở epoch |
| --- | --- | ---: | ---: | ---: |
| **08A — head-only, seed 42** | **Chưa train; chưa có run/checkpoint/kết quả** | — | — | — |
| **08B — full-finetune, seed 42** | **Completed, early stopping** | **58,53%** | **14** | **24** |

Không có kết quả test 08 và chưa có cặp A/B trong bản 08 để kết luận về đóng băng.

So sánh B với B, cùng seed 42:

| Chỉ số tại best checkpoint | 07B | 08B |
| --- | ---: | ---: |
| Val mIoU | 55,92% | **58,53%** |
| Val loss | 0,5555 | **0,4523** |
| Train-eval mIoU | 91,52% | 88,69% |
| Gap train–val | 35,59 điểm % | **30,16 điểm %** |

| Lớp | IoU 07B | IoU 08B | Chênh lệch (điểm %) |
| --- | ---: | ---: | ---: |
| Background | 85,80% | 86,67% | +0,87 |
| Bottle | 68,77% | 75,07% | +6,30 |
| Chair | 21,50% | 31,51% | +10,00 |
| Dining table | 69,48% | 65,40% | −4,09 |
| Potted plant | 61,13% | 62,32% | +1,19 |
| Sofa | 20,93% | 24,51% | +3,58 |
| TV/Monitor | 63,85% | 64,23% | +0,38 |

**Đánh giá:** ColorJitter cải thiện val mIoU **2,61 điểm %** trong lượt này, 6/7 lớp
tăng. Trung bình IoU của riêng 6 lớp đồ vật tăng 50,94%→53,84%, nên cải thiện không
chỉ đến từ background. Tuy nhiên, sofa/chair còn yếu, dining table giảm và mask
vẫn có vùng nhầm/thiếu. Cuối epoch 24, train đạt 94,45% nhưng val 57,57%, val loss
0,5965: overfitting vẫn rõ, nên dùng `best.pt` epoch 14 thay vì model cuối.

Kết luận giới hạn ở **một seed và 30 ảnh validation**, chưa chứng minh hiệu quả tổng
quát hoặc cải thiện trên test. Không tăng epoch đơn thuần để khắc phục plateau.

## 7. Môi trường và kiểm tra đã thực hiện

Môi trường đã dùng trên máy hiện tại:

| Thành phần | Giá trị đã ghi nhận |
| --- | --- |
| Python trong venv | 3.10.10, `F:\resnet18_voc_seg\venv\Scripts\python.exe` |
| PyTorch / torchvision | 2.14.1 / 0.29.2, CPU build |
| NumPy / Pillow | 2.2.6 / 12.3.0 |
| matplotlib / tqdm | 3.10.9 / 4.70.1 |
| Runtime | CPU float32, 8 torch threads, deterministic |

[requirements.lock.txt](06_fpn_experiment/requirements.lock.txt) lưu phiên bản đã
ghi nhận. `requirements.txt` là dependency bootstrap; torch/torchvision cài riêng.
Không nhầm Python hệ thống/MSYS mà phiên agent nhìn thấy với Python trong venv.

Đã có và đã chạy kiểm tra cho mapping/void, metric, split, RNG, model, optimizer,
checkpoint/resume, native padding/unpadding, augmentation và xuất report/overlay.
Riêng 08 có **11 contract tests pass**, gồm validation không jitter, mask/flip không
đổi, RNG tái lập và engine không sửa module frozen của 07. Đã xác minh lại data 06/07
và hash pretrained khi upload data/trọng số. Đây là bằng chứng kiểm tra tại các mốc
đã thực hiện, không phải cam kết mọi test sẽ pass ngay trên máy mới.

## 8. File cần đọc và cách tiếp tục trên máy hiện tại

| Thành phần | Vị trí |
| --- | --- |
| Hướng dẫn baseline 06 | [06_fpn_experiment/README.md](06_fpn_experiment/README.md) |
| Hướng dẫn data/native pilot | [07_fpn_expanded/README.md](07_fpn_expanded/README.md) |
| Hướng dẫn ColorJitter | [08_fpn_colorjitter/README.md](08_fpn_colorjitter/README.md) |
| Core package | `06_fpn_experiment/src/fpn_experiment/` |
| Native data/training engine | `07_fpn_expanded/expanded_data.py`, `expanded_train.py` |
| Jitter và adapter engine | `08_fpn_colorjitter/color_data.py`, `experiment.py` |
| Report ColorJitter | `08_fpn_colorjitter/report.py` |
| Checkpoint/log local | `<experiment>/runs/seed_<seed>/<mode>/` |

08 nạp một instance riêng của engine 07 và thay output root/loader/config trong
instance đó. Nó phụ thuộc code 06/07, vì vậy không chuyển riêng thư mục 08 rồi
mong chạy độc lập. Giữ nguyên cả các thư mục phụ thuộc và tên đường dẫn.

Tại workspace gốc, dùng venv đã có:

```powershell
cd F:\resnet18_voc_seg
.\venv\Scripts\Activate.ps1
python .\08_fpn_colorjitter\run.py status
python .\08_fpn_colorjitter\run.py check
```

Xuất lại report của **08B đã hoàn tất** trên máy còn checkpoint:

```powershell
python -u .\08_fpn_colorjitter\run.py report --mode full_finetune
Invoke-Item .\08_fpn_colorjitter\report\full_finetune\qualitative_val.png
```

**08A chưa chạy.** Chỉ nếu người dùng quyết định cần bổ sung cặp A/B của 08, lệnh là:

```powershell
python -u .\08_fpn_colorjitter\run.py train --mode head_only --seed 42
python -u .\08_fpn_colorjitter\run.py report --mode head_only
```

Các lệnh trên là hướng dẫn, không phải xác nhận 08A đã được thực thi. Agent/người
tiếp nhận không tự khởi động train/preflight/backward; người dùng muốn tự chạy để
quan sát, trừ khi có chỉ định mới. Không chạy hai lượt cùng thư mục run.

Baseline 06 có `evaluate` cho test và `report`; 07/08 hiện chỉ có report validation,
**chưa có lệnh test cuối riêng cho native experiment trong CLI 07/08**. Không dùng
lệnh evaluate của 06 để chấm checkpoint native 07/08 vì pipeline/model metadata khác.

## 9. GitHub đã có gì và khi chuyển sang máy khác còn thiếu gì

### 9.1. Đã đưa lên nhánh main

- Code, spec, task, test, split/manifest và report/ảnh hiện có đến 08.
- Đúng 760 ảnh gốc + 760 mask của các split thí nghiệm.
- Bộ demo đã lọc: 160 cặp train, 40 cặp val và 20 ảnh preview.
- [Pretrained ResNet18](03_pretrained_weights/checkpoints/resnet18-f37072fd.pth),
  46.830.571 byte (~44,66 MiB).

SHA-256 pretrained ResNet18:

```text
f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
```

Các commit tham chiếu: `25b99d4` (code/report), `3641c2f` (data đã chọn), `8f79eaf`
(pretrained ResNet18). `.gitattributes` tắt tự động đổi newline để giữ byte/hash code
khi clone trên Windows/Linux. `.gitignore` tiếp tục loại venv, phần VOC không dùng,
training state và các checkpoint kết quả.

### 9.2. Chưa có trên GitHub

**Các checkpoint đã train `best.pt`, `last.pt` và thư mục `runs/` không được upload.**
Không nhầm chúng với pretrained ResNet18 đã có trong repo. Nếu bên tiếp nhận cần
inference, xuất report lại hoặc resume, phải chuyển thêm artifact local tương ứng:

| Bản | Lượt có trên máy | File `.pt` local | Dung lượng `.pt` tham khảo |
| --- | --- | ---: | ---: |
| 06 | A/B × 3 seed | 12 | ~1.103 MiB |
| 07 | A/B seed 42 | 4 | ~368 MiB |
| 08 | **Chỉ B seed 42** | 2 | ~269 MiB |

Chuyển trọn folder run cần dùng, gồm `best.pt`, `last.pt`, `config.json`,
`history.json`, `status.json`, và lock thí nghiệm ở thư mục cha. Với inference/report,
`best.pt` và metadata vẫn cần được giữ nhất quán; với resume còn cần state optimizer,
scheduler/RNG đã nằm trong `last.pt`. Không tự đưa các checkpoint này lên public repo
trong phạm vi công việc bàn giao hiện tại.

### 9.3. Giới hạn chuyển môi trường

**Clone repo chưa đồng nghĩa có thể resume hoặc train tiếp ngay trên máy mới.**
Lock lưu cả môi trường, phiên bản thư viện, đường dẫn Python, config và hash nguồn.
Đường dẫn/OS/package khác có thể bị từ chối bởi kiểm tra lock/resume dù data đã đủ.

- Giữ nguyên lock của các lượt cũ như bằng chứng, không sửa/xóa chỉ để bỏ qua lỗi.
- Muốn chạy mới trên môi trường khác cần thiết kế cơ chế migration hoặc thí nghiệm
  mới riêng, ghi rõ môi trường mới và giữ artifact gốc.
- Muốn resume đúng lượt cũ cần kiểm tra tương thích trước; không sửa config trong
  checkpoint để lách đối chiếu.
- Không sửa `.py` trong code đã khóa của 06/07/08; các report/checkpoint đang phụ
  thuộc hash của chúng. Thay đổi thuật toán phải tách phiên bản/experiment mới.

## 10. Việc còn lại để bên tiếp nhận quyết định

| Ưu tiên | Công việc | Trạng thái và điều kiện |
| --- | --- | --- |
| 1 | Kiểm kê/copy checkpoint nếu đổi máy | Bắt buộc nếu cần dùng model đã train; Git hiện chưa có các file này |
| 1 | Làm rõ cách chạy trên môi trường mới | Chưa có workflow migration lock; không coi clone là sẵn sàng resume |
| 2 | Kết luận mức hiệu quả của 08B | Đã có bằng chứng +2,61 điểm % validation seed 42; chưa có test/đa seed |
| 2 | Bổ sung 08A nếu cần so A/B với ColorJitter | **Chưa train**, không điền điểm dự đoán vào bảng |
| 2 | Bổ sung đánh giá test native 07/08 | CLI 07/08 chưa có; cần chọn best bằng validation, unpad đúng, lưu checksum và cache, không tuning theo test |
| 3 | Mở rộng nhiều seed cho native pilot | 07/08 hardcode seed 42 ở nhiều chỗ; cần thí nghiệm mới/điều chỉnh có kiểm soát, không chỉ đổi tham số CLI |
| 3 | Cập nhật checklist TASKS.md theo evidence | Chưa đồng bộ toàn bộ ô kiểm; cần phân biệt code đã viết, test pass và lượt train completed |
| 3 | Thử tối ưu tiếp khi có yêu cầu | Class-weight CE có giới hạn hoặc backbone LR 3e-5 là đề xuất chưa chạy trong 06–08; thử riêng từng thay đổi |

Không cần tự làm hết các hướng tối ưu mới để hoàn thành bàn giao. Các kết quả đã có
phải được giữ nguyên và phân biệt với đề xuất. Nếu mở rộng đánh giá, nhớ baseline 06
đã dùng tập test 30 ảnh để báo cáo; các lượt tiếp theo vẫn chỉ dùng validation để
chọn cấu hình, không đọc test liên tục nhằm tối ưu.

## 11. Ngữ cảnh ngắn để chuyển cho bên tiếp nhận

> Dự án semantic segmentation 7 lớp, ResNet18 + FPN, so sánh head-only (A) và
> full-finetune (B). Bàn giao đến bản 08. Baseline 06 đã chạy đủ 6 lượt và có test:
> A 35,41%±1,14 điểm %, B 34,90%±1,64 điểm %, chưa có mode thắng nhất quán.
> Bản 07 dùng 700/30/30 ảnh native, đã có A/B seed 42 với val 52,48%/55,92%.
> Bản 08 thêm ColorJitter, **chỉ 08B đã train**, val tốt nhất 58,53% epoch 14;
> **08A chưa train**. 07/08 chưa có kết quả test trong bàn giao và CLI chưa có
> test native riêng. Repo đã có data subset và pretrained ResNet18, chưa có
> checkpoint các lượt đã train/runs. Cần giữ nguyên code/data/lock đã đóng băng;
> chuyển máy phải xử lý môi trường/lock và chuyển checkpoint riêng. Người dùng
> muốn tự chạy train, không tự khởi động hoặc thay cấu hình giữa các lượt.
