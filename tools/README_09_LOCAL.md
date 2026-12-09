# Chuyển môi trường cho 09A / head_only / seed 42

Bản chạy trên máy hiện tại nằm tại `09_semantic_fpn_coco_local`, tạo bằng:

```powershell
Set-Location H:\Segmentation_train
.\.venv\Scripts\python.exe .\tools\migrate_09_environment.py prepare
```

Lệnh chỉ kiểm tra checksum dữ liệu/nguồn và tạo bản code/config riêng, không
khởi tạo model, forward, backward, technical preflight hoặc huấn luyện.

- Copy đúng byte source, tests và manifest/snapshot official của 09.
- Giữ nguyên kiến trúc, optimizer, LR, seed, split, augmentation và source hashes.
- Chỉ thay `config.environment` trong lock **mới**; ghi Python, thư viện, thiết bị,
  executable và 8 CPU threads của môi trường mới.
- Không sửa lock/code 06–09 gốc và không copy checkpoint/runs từ máy cũ.
- Lưu lock gốc tại `09_semantic_fpn_coco_local/provenance/original.experiment.lock.json`
  và ghi khác biệt môi trường trong `provenance/migration.json`.
- Chạy lại `prepare` là idempotent nếu source, data và môi trường không đổi.
  Không ghi đè file/lock có nội dung khác.

Đây là **lượt train mới** trong môi trường mới, không phải resume checkpoint của
máy cũ. Kết quả có thể khác do phiên bản Python/PyTorch/thư viện. So sánh A/B mới
cần dùng chung bản local và môi trường này.

## Các lệnh bạn tự chạy

```powershell
Set-Location H:\Segmentation_train

# Tải bù COCO còn thiếu theo đúng URL/checksum manifest cũ; không đổi snapshot:
.\.venv\Scripts\python.exe .\tools\migrate_09_environment.py assets

# Contract checks: chỉ forward, không backward/preflight/train:
.\.venv\Scripts\python.exe .\tools\run_09_local.py check

# Chỉ sau khi check OK: train riêng 09A, seed 42:
.\.venv\Scripts\python.exe -u .\tools\run_09_local.py train --mode head_only --seed 42
```

Lệnh train kế thừa CLI gốc: tự thực hiện technical preflight bằng model tạm nếu
chưa có kết quả kiểm tra trên code hiện tại, sau đó train mode được yêu cầu.
Preflight gốc kiểm tra cả hai mode; chỉ có **09A head_only** được lưu thành lượt train.

`run_09_local.py` thiết lập đúng 8 torch threads, kiểm tra môi trường và lock trước
khi gọi CLI. Dùng launcher này thay cho chạy trực tiếp `09_semantic_fpn_coco_local/run.py`.

```powershell
# Xem trạng thái:
.\.venv\Scripts\python.exe .\tools\run_09_local.py status --mode head_only

# Khi đã có checkpoint local bị gián đoạn:
.\.venv\Scripts\python.exe -u .\tools\run_09_local.py train --mode head_only --seed 42 --resume

# Sau khi 09A hoàn tất:
.\.venv\Scripts\python.exe .\tools\run_09_local.py report --mode head_only
```

Checkpoint: `09_semantic_fpn_coco_local/runs/seed_42/head_only/`.
Báo cáo: `09_semantic_fpn_coco_local/report/head_only/`.
Thư mục local được gitignore vì chứa lock theo máy và artifact được sinh ra;
script migration/launcher được giữ trong repo để tái tạo. Không tự đánh giá test
hoặc khởi động train trong quá trình chuyển môi trường.
