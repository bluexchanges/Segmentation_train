# Bộ test theo spec FPN

Bộ test kiểm tra pipeline mới trong src/fpn_experiment, không import hoặc sửa code demo trong 04_scripts. Pipeline mới đã có code; các test vẫn giữ hợp đồng hành vi ban đầu. Không có mock implementation hoặc hàm trả kết quả cố định để làm test xanh.

Runner dùng unittest của Python, không cần pytest để liệt kê/chạy các test không có phụ thuộc ngoài. Các test tensor cần môi trường production có NumPy, Pillow, PyTorch, torchvision; phiên bản tương thích sẽ được khóa khi thực hiện T01. Test không tự cài thư viện hoặc tải trọng số/dữ liệu.

## Chạy từ thư mục gốc dự án

~~~powershell
# Logic thuần Python, không chạy bước train/backward hoặc cần PyTorch.
python .\06_fpn_experiment\run_tests.py --suite logic --report .\06_fpn_experiment\checks\results\logic.json

# Liệt kê toàn bộ test, không chạy và không xác nhận pass.
python .\06_fpn_experiment\run_tests.py --suite all --list --report .\06_fpn_experiment\checks\results\collected.json

# Kiểm tra dữ liệu/trọng số gốc sẵn có, không cần pipeline mới hay PyTorch.
python .\06_fpn_experiment\run_tests.py --suite source --report .\06_fpn_experiment\checks\results\source.json

# Unit: config, split, RNG, transforms, FPN, metric, optimizer và early stopping.
python .\06_fpn_experiment\run_tests.py --suite unit --report .\06_fpn_experiment\checks\results\unit.json

# Chạy ngắn với dữ liệu tổng hợp: train/eval, NaN/Inf và checkpoint/resume.
python .\06_fpn_experiment\run_tests.py --suite integration --report .\06_fpn_experiment\checks\results\integration.json

# Sau khi T03 đã xuất ba file split thật.
python .\06_fpn_experiment\run_tests.py --suite artifacts --report .\06_fpn_experiment\checks\results\artifacts.json

# Kiểm tra GPU thực sự: batch 8, 320x320, float32, deterministic forward/backward.
python .\06_fpn_experiment\run_tests.py --suite gpu --report .\06_fpn_experiment\checks\results\gpu.json

# Toàn bộ, bao gồm các điều kiện dữ liệu và GPU.
python .\06_fpn_experiment\run_tests.py --suite all --report .\06_fpn_experiment\checks\results\all.json
~~~

Trong PowerShell của bạn, dùng .\venv\Scripts\python.exe thay cho python trong các ví dụ trên. Venv cũ đã được xác minh hoạt động với Python 3.10.10 và PyTorch 2.14.1+cpu; không cần tạo venv mới. Launcher py mặc định chọn Python 3.14.3, vì vậy không dùng py -m để chạy test/cài dependency cho venv này.

## Diễn giải kết quả

- Exit 0: mọi test được chọn đã pass; với --list chỉ có nghĩa collection thành công, JSON ghi status=collected.
- Exit 1: có assertion thất bại, lỗi chạy hoặc lỗi collection.
- Exit 2: còn test bị chặn/skip hoặc không có test nào được chọn. Không được coi đây là pass.
- Report có số test collected/executed/passed/blocked và lý do chặn từng test. Thiếu implementation, thư viện, artifact hoặc CUDA được ghi rõ.
- GPU chỉ chạy khi được chọn bằng --suite gpu/all. Không mock GPU, không đổi precision, batch size hoặc bỏ deterministic để làm test pass.
- GPU test gọi train_epoch thật, gồm backend bilinear/CE deterministic được ghi trong cấu hình; không thay bằng một vòng backward riêng khác pipeline production.
- Report của suite source pass không có nghĩa pipeline, split mới hoặc thí nghiệm đã đạt tiêu chí hoàn thành.

Các test không thực hiện 6 lượt baseline và không ghi vào runs/. Chỉ dùng dữ liệu tổng hợp nhỏ và thư mục tạm cho unit/integration. Kiểm tra source/artifacts chỉ đọc dữ liệu hiện có.

## Nhóm kiểm tra và truy nguyên spec

| File | Hành vi chính | Task / mục spec |
| --- | --- | --- |
| test_config.py | Baseline, epoch cấu hình được, kế hoạch 6 lượt | T02 / 5 |
| test_splits.py | Quota, không trùng, đúng nguồn, vật nhỏ, thống kê | T03 / 3 |
| test_randomness.py | Seed ổn định qua process, tách RNG, thứ tự epoch | T04 / 5 |
| test_transforms.py | Remap, normalize, crop/flip/pad, mask gốc, fallback | T04 / 3 |
| test_model.py | Feature maps, skip levels, freeze/BN, pretrained | T05 / 4–5 |
| test_metrics.py | Confusion matrix tính tay, void, loss, resize logits | T06 / 6 |
| test_optimizer.py | Tham số trainable, LR từng nhóm, AdamW, Cosine | T07 / 5 |
| test_early_stopping.py | Best checkpoint khác mốc patience, tie, resume | T07 / 5 |
| test_training.py | Batch cuối, NaN/Inf trước step, eval đúng và không cập nhật model | T07–T08 / 5–6 |
| test_checkpoint.py | Resume tương đương liên tục, RNG, hash, atomic write | T07–T08 / 5 |
| test_assets.py | VOC/trọng số gốc; kiểm tra split thật bằng mask thật | T01, T03 / 3–5 |
| test_reporting.py | SD mẫu, ghép seed, seed ngoại lệ, kết quả thiếu/lỗi | T10 / 6 |
| test_gpu.py | Khả năng chạy baseline trên GPU thực tế | T08 / 5 |

Xem CONTRACT.md để biết API mà test gọi. Tên API là lựa chọn tổ chức code để triển khai; có thể dùng adapter mỏng nếu cấu trúc code sau này khác, nhưng adapter phải gọi pipeline thật và không được thay thế logic đang được kiểm tra.

## Các tiêu chí vẫn cần đánh giá khi bàn giao

Test tự động không thay thế 6 lượt huấn luyện, kiểm tra trực quan ảnh/mask và ảnh định tính, chất lượng lập luận trong báo cáo, hay kết luận thực nghiệm. Mức overfit/mIoU không có ngưỡng điểm bắt buộc để làm test pass. Không ép mode nào phải thắng.
