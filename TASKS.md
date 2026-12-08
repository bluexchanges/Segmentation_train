# Task triển khai thí nghiệm ResNet18 + FPN

Nguồn yêu cầu: [Spec Semantic Segmentation với ResNet18 (PASCAL VOC 2012).md](<Spec Semantic Segmentation với ResNet18 (PASCAL VOC 2012).md>).

Tài liệu này phân rã công việc và đối chiếu phạm vi; không thay đổi baseline của spec. Code pipeline đã được viết trong 06_fpn_experiment, kèm lệnh để người dùng tự chạy theo README. Các checklist bên dưới chỉ đánh dấu hoàn tất khi đã kiểm chứng đầu ra; không xem việc viết code là đã hoàn thành huấn luyện/thí nghiệm.

Bộ test cho các task đã được viết riêng tại [06_fpn_experiment/checks/README.md](06_fpn_experiment/checks/README.md), kèm [hợp đồng API](06_fpn_experiment/checks/CONTRACT.md). Viết/collect test không đồng nghĩa các task T01–T12 hoặc kiểm tra T08 đã hoàn tất. Runner báo rõ test pass, fail và bị chặn do thiếu môi trường hoặc artifact. Theo yêu cầu người dùng, agent không tự chuẩn bị split, chạy preflight/backward hoặc khởi động các lượt train; những lệnh đó để người dùng chủ động thực hiện và quan sát.

## 1. Kết luận về độ đầy đủ và phạm vi

- Spec đủ để bắt đầu triển khai thí nghiệm FPN: đã có mục tiêu, dữ liệu, kiến trúc, hai mode, cấu hình huấn luyện, metric, quy tắc dừng, tái lập, báo cáo và tiêu chí hoàn thành.
- Không cần thêm thí nghiệm nghiên cứu để hoàn thành phạm vi hiện tại: chỉ 2 mode × 3 seed = 6 lượt baseline FPN. Các lượt kiểm tra kỹ thuật được lưu riêng, không đưa vào bảng baseline.
- Tạo môi trường chạy, cấu hình, CLI, cấu trúc thư mục, batch đánh giá với mask khác kích thước, ghi checkpoint an toàn và tổng hợp kết quả là chi tiết triển khai cần thiết để đáp ứng spec; không làm tăng phạm vi nghiên cứu.
- Đủ yêu cầu không đồng nghĩa đã xác minh khả năng chạy: quota split phải được kiểm chứng bằng split thật; VRAM, tốc độ và hỗ trợ deterministic phải được kiểm tra trên môi trường thực tế trước 6 lượt chính.

## 2. Cấu trúc bàn giao dự kiến

Tạo `06_fpn_experiment/` để tách khỏi demo. Đọc trực tiếp VOC gốc trong `01_raw_data/VOCdevkit/VOC2012` và tái sử dụng trọng số pretrained hợp lệ trong `03_pretrained_weights`; không sửa hoặc xóa kết quả demo.

```text
06_fpn_experiment/
  README.md
  requirements.txt
  configs/
  src/
  scripts/
  checks/
  splits/
  runs/
    seed_42/head_only/
    seed_42/full_finetune/
    seed_43/head_only/
    seed_43/full_finetune/
    seed_44/head_only/
    seed_44/full_finetune/
  results/
  report/
```

Tên file/module cụ thể có thể lựa chọn khi triển khai; những lựa chọn đó không được thay đổi cấu hình hoặc quy trình thí nghiệm trong spec.

## 3. Danh sách task và phụ thuộc

| ID | Task | Phụ thuộc | Đối chiếu spec |
| --- | --- | --- | --- |
| T01 | Chuẩn bị và xác minh môi trường | Không | Mục 2, 5 |
| T02 | Tổ chức project, cấu hình và định danh lượt chạy | Không | Mục 2, 5, 7 |
| T03 | Tạo và kiểm tra split 200 ảnh | T01, T02 | Mục 3 |
| T04 | Dataset, transforms và RNG dữ liệu | T03 | Mục 3, 5 |
| T05 | ResNet18 + FPN và hai mode | T01, T02 | Mục 4, 5 |
| T06 | Loss và bộ đánh giá thống nhất | T04 | Mục 6 |
| T07 | Trainer, checkpoint, resume và log | T04, T05, T06 | Mục 5, 6, 9 |
| T08 | Kiểm tra toàn pipeline và khóa baseline | T07 | Mục 5, 8 |
| T09 | Thực hiện 6 lượt huấn luyện | T08 | Mục 5, 8, 9 |
| T10 | Đánh giá test và tổng hợp số liệu | T09 | Mục 6 |
| T11 | Ảnh định tính và báo cáo phân tích | T10 | Mục 6, 7 |
| T12 | Kiểm tra bàn giao và hướng dẫn chạy lại | T11 | Mục 7, 8 |

### T01 — Chuẩn bị và xác minh môi trường

- [x] Xác minh ngoài sandbox: venv cũ chạy được với Python 3.10.10; py hoạt động và mặc định chọn Python 3.14.3. Lỗi Access denied trước đó là giới hạn sandbox, không phải venv hỏng.
- [ ] Tận dụng venv cũ: đã import được torch 2.14.1+cpu, torchvision 0.29.2+cpu, NumPy, Pillow và matplotlib; pip check không báo dependency hỏng. Còn bổ sung tqdm và lưu thông tin/lock của môi trường trước thí nghiệm.
- [ ] Ghi thiết bị, VRAM, driver, CUDA/cuDNN, hệ điều hành và cài đặt deterministic; kiểm tra nạp trọng số pretrained sẵn có.
- [ ] Kiểm tra quyền ghi và dung lượng trống cho checkpoint, log và ảnh kết quả trong workspace.

**Hoàn thành khi:** import thư viện, nhận diện thiết bị và nạp trọng số thành công; lưu thông tin môi trường. VRAM khi backward và hỗ trợ deterministic toàn pipeline được xác nhận ở T08.

### T02 — Tổ chức project, cấu hình và định danh lượt chạy

- [ ] Tạo cấu trúc riêng; đường dẫn dữ liệu/trọng số là tham số cấu hình.
- [ ] Cấu hình đầy đủ theo spec, CLI có `--mode head_only|full_finetune`, seed, đường dẫn cấu hình và resume.
- [ ] Mỗi lượt có thư mục riêng, trạng thái rõ ràng: chưa chạy, đang chạy, hoàn tất, gián đoạn hoặc thất bại; không ghi đè lượt cũ ngoài thao tác resume được kiểm tra.
- [ ] Lưu cấu hình đã resolve, hash nguồn/split và định danh mã nguồn; lưu kiểm tra kỹ thuật ngoài các thư mục baseline.

**Hoàn thành khi:** đọc/kiểm tra cấu hình được, xác định đủ 6 lượt và đường dẫn đầu ra, không phụ thuộc code demo.

### T03 — Tạo và kiểm tra split 200 ảnh

- [ ] Kiểm tra ảnh/mask trong VOC Segmentation train; chỉ chọn ảnh có ít nhất một lớp mục tiêu trong mask gốc.
- [ ] Chọn và chia có ràng buộc bằng split seed 42: 140 train, 30 val, 30 test; quota từng lớp đồ vật tối thiểu 20/5/4.
- [ ] Lưu ba file ID và cấu hình/thuật toán chọn mẫu để tái lập; không lọc thêm vật nhỏ theo diện tích.
- [ ] Kiểm tra nguồn ID, ảnh/mask tương ứng, kích thước khớp nhau, giá trị mask, không trùng ID và đủ 7 lớp trong từng split.
- [ ] Xuất thống kê ảnh/pixel theo lớp cho từng split, gồm số pixel void riêng.

**Hoàn thành khi:** split thật vượt qua mọi kiểm tra, chạy lại cùng cấu hình tạo cùng danh sách ID. Số ảnh nguồn đã kiểm kê không thay thế bước kiểm chứng này.

### T04 — Dataset, transforms và RNG dữ liệu

- [ ] Remap 6 lớp, background và void đúng spec; giữ kích thước và mask ground truth gốc cho đánh giá.
- [ ] Implement đúng thứ tự resize, scale, pad, crop, flip, normalize; ghi nhận fallback khi crop toàn void.
- [ ] Dùng pipeline đánh giá không augmentation cho train-eval, val và test.
- [ ] Tách RNG thứ tự mẫu/augmentation khỏi RNG mô hình; cùng seed, epoch, ID phải cho cùng augmentation ở hai mode và sau resume.
- [ ] Collate ảnh đầu vào 320×320 thành batch; giữ mask gốc khác kích thước trong danh sách và xử lý loss/metric theo ảnh, không ép stack hoặc pad ground truth làm thay đổi đánh giá.

**Hoàn thành khi:** kiểm tra trực quan ảnh/mask khớp hình học, giá trị lớp hợp lệ, padding void đúng và dữ liệu theo cặp A/B tái lập được.

### T05 — ResNet18 + FPN và hai mode

- [ ] Lấy đúng bốn feature map; dựng head FPN cộng skip connection theo spec.
- [ ] Mode A chỉ train head, backbone giữ nguyên tham số và buffers BatchNorm; Mode B train toàn bộ backbone/head.
- [ ] Tạo/lưu khởi tạo head theo seed để hai mode bắt đầu giống nhau; kiểm tra hash trọng số backbone pretrained.
- [ ] Ghi tổng tham số và tham số trainable cho từng mode.

**Hoàn thành khi:** logits có shape N×7×320×320; kiểm tra gradient, cập nhật trọng số và BatchNorm đúng từng mode.

### T06 — Loss và bộ đánh giá thống nhất

- [ ] Cross-Entropy không class weight, bỏ qua 255; tổng hợp loss theo số pixel hợp lệ.
- [ ] Resize logits về kích thước gốc trước argmax; confusion matrix toàn split cho IoU/mIoU/pixel accuracy.
- [ ] Xử lý union bằng 0 và dữ liệu không hợp lệ theo spec; không âm thầm bỏ lớp.
- [ ] Xuất train-eval/val loss, mIoU và gap; kiểm chứng bằng ví dụ nhỏ có kết quả tính tay, gồm pixel void và batch không cùng kích thước mask.

**Hoàn thành khi:** kết quả số khớp ví dụ kiểm chứng và không phụ thuộc cách chia batch đánh giá, trong sai số số học phù hợp.

### T07 — Trainer, checkpoint, resume và log

- [ ] AdamW, nhóm LR, weight decay, Cosine, batch cuối và float32 đúng spec.
- [ ] Sau mỗi epoch: train-eval và validation; cập nhật checkpoint tốt nhất và bộ đếm early stopping theo hai quy tắc riêng.
- [ ] Lưu `best.pt`, `last.pt`, lịch sử metric, cấu hình, RNG, optimizer, scheduler và trạng thái early stopping; ghi file tạm rồi thay file đích để hạn chế checkpoint dở khi gián đoạn.
- [ ] Resume ở mốc epoch hoàn tất, không lặp log hoặc sai lịch LR; kiểm tra cấu hình/hash trước khi nạp.
- [ ] Đo thời gian các pha, bộ nhớ GPU; phát hiện lỗi số học và lưu trạng thái thất bại theo spec.

**Hoàn thành khi:** chạy ngắn được cả hai mode, dừng đúng, chọn đúng checkpoint và tiếp tục được sau gián đoạn mà giữ trạng thái thí nghiệm.

### T08 — Kiểm tra toàn pipeline và khóa baseline

- [ ] Chạy forward/backward với batch size 8 và ảnh 320×320 trên thiết bị dự kiến, gồm Mode B; xác minh VRAM và deterministic trong đường tính thật.
- [ ] Kiểm tra batch cuối 4 ảnh, optimizer groups, backbone/BatchNorm của Mode A/B, luồng eval và trạng thái train sau eval.
- [ ] Kiểm tra early stopping/checkpoint với chuỗi metric biết trước, gồm cải thiện nhỏ hơn min_delta và trường hợp bằng điểm.
- [ ] So sánh một lượt kiểm tra ngắn chạy liên tục với cùng lượt bị ngắt/resume tại mốc epoch: thứ tự dữ liệu, augmentation, LR, bộ đếm và trạng thái mô hình phải phù hợp yêu cầu tái lập.
- [ ] Ước lượng thời gian từ lượt kiểm tra ngắn; lưu kết quả kiểm tra riêng, không sử dụng test để điều chỉnh pipeline.
- [ ] Khóa cấu hình, split và mã nguồn dùng cho 6 lượt chính.

**Hoàn thành khi:** các kiểm tra bắt buộc đạt; không còn lỗi triển khai/thiết bị chưa xử lý. Nếu không đáp ứng cấu hình thì ghi trở ngại và đề xuất cách giải quyết theo spec trước T09.

### T09 — Thực hiện 6 lượt huấn luyện

- [ ] Seed 42: head_only.
- [ ] Seed 42: full_finetune.
- [ ] Seed 43: head_only.
- [ ] Seed 43: full_finetune.
- [ ] Seed 44: head_only.
- [ ] Seed 44: full_finetune.
- [ ] Theo dõi trạng thái, early stopping và lỗi; giữ cấu hình ban đầu khi Mode B dao động, không loại seed kém.

**Hoàn thành khi:** đủ 6 lượt hợp lệ với checkpoint/log, hoặc ghi rõ thí nghiệm chưa hoàn tất do lượt thất bại. Không thay lượt thất bại bằng cấu hình được chỉnh sau đó.

### T10 — Đánh giá test và tổng hợp số liệu

- [ ] Khi huấn luyện kết thúc và cấu hình đã khóa, đánh giá test bằng checkpoint tốt nhất theo validation của từng lượt hợp lệ.
- [ ] Xuất IoU từng lớp, mIoU, pixel accuracy và số liệu tài nguyên cho từng mode/seed.
- [ ] Tổng hợp trung bình, độ lệch chuẩn mẫu và chênh lệch B−A theo cặp seed; ghi đủ số lượt hợp lệ.
- [ ] Xuất bảng máy đọc được và dữ liệu nguồn để vẽ lại biểu đồ/báo cáo.

**Hoàn thành khi:** số liệu truy được về đúng split, checkpoint và cấu hình; thiếu lượt thì thể hiện rõ, không báo thành kết quả đầy đủ.

### T11 — Ảnh định tính và báo cáo phân tích

- [ ] Vẽ đầy đủ các đường cong và so sánh train–val tại checkpoint được chọn.
- [ ] Tạo lưới ít nhất 8 ảnh test gồm ca tốt/ca hỏng, cùng ID và bảng màu cho ground truth/A/B; ghi rõ seed/checkpoint và cách chọn ảnh.
- [ ] Phân tích từng lớp, overfit, bất ổn và lý do dừng; phân biệt quan sát, giả thuyết và đề xuất chưa chạy.
- [ ] Kết luận trong giới hạn bộ 200 ảnh/split/cấu hình; cho phép chưa thấy khác biệt rõ và không suy diễn ý nghĩa thống kê.
- [ ] Đề xuất hướng xử lý khi không cải thiện, không tự thực hiện thí nghiệm mở rộng.

**Hoàn thành khi:** mỗi kết luận có bằng chứng từ bảng/đường cong/ảnh; báo rõ giới hạn và các lượt thất bại nếu có.

### T12 — Kiểm tra bàn giao và hướng dẫn chạy lại

- [ ] README có lệnh chuẩn bị split, kiểm tra, train, resume, eval và tạo báo cáo; chỉ rõ môi trường và đầu ra.
- [ ] Đối chiếu đủ sản phẩm theo mục 7 và tiêu chí theo mục 8 của spec.
- [ ] Kiểm tra liên kết/đường dẫn, cấu hình đi kèm checkpoint, trạng thái 6 lượt và khả năng đọc lại số liệu; không train lại toàn bộ nếu không có vấn đề mới cần kiểm chứng.

**Hoàn thành khi:** có hướng dẫn và đầy đủ artifact để người khác chạy lại trên môi trường tương ứng, các phần chưa hoàn thành được đánh dấu trung thực.

## 4. Việc kỹ thuật cần thiết nhưng không phải thí nghiệm mới

| Công việc | Vì sao cần | Giới hạn |
| --- | --- | --- |
| Xác minh và hoàn thiện môi trường Python | Venv cũ đã chạy được; còn thiếu tqdm và cần lưu thông tin tái lập | Tái sử dụng venv; không mặc định cài lại PyTorch hoặc nâng cấp Python |
| Tổ chức thư mục, config, CLI, trạng thái lượt chạy | Tách demo, quản lý 6 lượt và truy nguyên kết quả | Không cần dashboard, dịch vụ hoặc cơ sở dữ liệu |
| Thuật toán chọn split có quota | Seed ngẫu nhiên thuần túy không bảo đảm quota | Không chọn split theo mIoU hoặc tự giảm quota |
| Collate mask gốc khác kích thước | Spec đánh giá ở độ phân giải ảnh gốc | Không thay metric bằng đánh giá trên mask 320×320 |
| Tách RNG, checkpoint an toàn và kiểm tra resume | Đáp ứng cùng augmentation và tiếp tục sau gián đoạn | Không bổ sung hệ thống huấn luyện phân tán |
| Script tổng hợp, biểu đồ và lệnh chạy lại | Tạo sản phẩm bàn giao từ cùng dữ liệu kết quả | Không thêm một ứng dụng sản phẩm riêng |

## 5. Việc ngoài phạm vi giai đoạn hiện tại

- Head đơn giản không skip connection; backbone/decoder khác, attention hoặc dilation mới.
- Class weight, Dice/Focal loss, thay augmentation hoặc tuning LR để tăng điểm; các hướng này chỉ được đề xuất trong báo cáo hoặc thực hiện như thí nghiệm mở rộng riêng.
- Đóng băng BatchNorm hay giảm LR Mode B để thay baseline bất ổn.
- Thêm seed/split, cross-validation, mở rộng quá 200 ảnh hoặc dùng VOC val chính thức vào thí nghiệm hiện tại.
- Classification, detection, instance segmentation, model deployment, API, giao diện web, Docker hoặc dịch vụ cloud mới khi không có nhu cầu triển khai cụ thể.
- AMP, gradient accumulation/clipping hoặc giảm batch size/kích thước ảnh để âm thầm thay cấu hình baseline. Nếu môi trường không đáp ứng, phải giải quyết theo mục 9 của spec trước các lượt chính.

## 6. Những điều chưa thể khẳng định chỉ bằng việc đọc spec

| Điều cần xác minh | Task giải quyết | Hệ quả nếu không đạt |
| --- | --- | --- |
| Môi trường và trọng số sẵn có sử dụng được | T01 | Chưa bắt đầu pipeline chạy thật |
| Split cụ thể thỏa đồng thời mọi quota | T03 | Không train với split sai; ghi rõ lớp/ràng buộc chưa đạt |
| Toàn pipeline hỗ trợ cấu hình deterministic trên thiết bị đã chọn | T08 | Ghi lỗi thực tế và phương án tuân thủ trước baseline |
| Batch size 8, 320×320, float32 đủ VRAM; thời gian thực tế | T08 | Báo trở ngại và đề xuất chung, không sửa riêng một mode |
| Sáu lượt train đều hợp lệ và A/B có khác biệt rõ | T09–T11 | Báo trạng thái/kết quả thực tế; không ép phải có mode thắng |

Các mục này là điều kiện thực thi hoặc kết quả cần đo, không phải phần thiếu mục tiêu nghiên cứu. Không cần chờ thêm một vòng mở rộng spec trước T01–T08.
