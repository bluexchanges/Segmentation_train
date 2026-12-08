# ResNet18 + FPN — hướng dẫn tự chạy và quan sát

Pipeline theo spec: 6 lớp đồ vật + background; 140 train / 30 val / 30 test; hai mode head_only/full_finetune; seed 42/43/44. Dữ liệu và trọng số đọc từ các thư mục gốc đã có, không tải lại VOC. Code demo và kết quả demo được giữ nguyên.

Code không tự train khi import, mở thư mục, đọc cấu hình hoặc chạy --help/plan/progress. Bạn chủ động chạy từng bước trong PowerShell. Không có lệnh ngầm chạy cả 6 lượt.

## 1. Dùng lại venv đã có

Đã xác minh ngoài sandbox: venv hiện tại hoạt động với **Python 3.10.10 Windows 64-bit**. PyTorch, torchvision, NumPy, Pillow và matplotlib đều import thành công; pip check báo không có dependency hỏng. Không cần tạo venv mới hoặc cài lại PyTorch để dùng bản CPU hiện có.

Máy có launcher py; py mặc định chọn Python 3.14.3, ngoài ra có Python 3.10.10 và 3.9. Vì vậy hãy gọi chính xác Python trong venv. Lần kiểm tra trước bị sandbox chặn chạy Python/py ngoài workspace và chỉ nhìn thấy Python MSYS; lỗi đó không phải bằng chứng venv bị hỏng.

Mở PowerShell:

~~~powershell
Set-Location F:\resnet18_voc_seg
py -0p
$fpnPython = (Resolve-Path .\venv\Scripts\python.exe).Path
& $fpnPython --version
& $fpnPython -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
~~~

Không cần Activate.ps1; gọi trực tiếp $fpnPython để không nhầm Python 3.14 mặc định của py, Python hệ thống hoặc Python MSYS.

## 2. Bổ sung đúng thư viện còn thiếu

Các phiên bản đã import thành công trong venv:

| Thành phần | Phiên bản |
| --- | --- |
| Python | 3.10.10 |
| torch | 2.14.1+cpu |
| torchvision | 0.29.2+cpu |
| NumPy | 2.2.6 |
| Pillow | 12.3.0 |
| matplotlib | 3.10.9 |

Hiện chỉ thiếu **tqdm** trong các thư viện dùng bởi pipeline mới. Bạn tự chạy lệnh cài bổ sung này:

~~~powershell
& $fpnPython -m pip install tqdm
$fpnDevice = "cpu"
& $fpnPython -m pip check
& $fpnPython .\06_fpn_experiment\run.py doctor --device $fpnDevice
~~~

doctor in thiết bị, phiên bản và hash trọng số; lưu checks/environment.json và requirements.lock.txt từ môi trường thực tế. requirements.txt dùng khi dựng môi trường khác; không cần cài lại toàn bộ trong venv đang dùng được.

Bản PyTorch hiện tại là CPU, torch.version.cuda=None và torch.cuda.is_available()=False. Chỉ đổi $fpnDevice sang cuda sẽ không biến bản CPU thành bản CUDA. Nếu sau này muốn dùng GPU NVIDIA, cần kiểm tra phần cứng/driver và chọn build tương thích theo [PyTorch Start Locally](https://pytorch.org/get-started/locally/) trước khi bắt đầu thí nghiệm mới. Dùng cùng thiết bị/môi trường cho cả 6 lượt. CPU có thể chậm hơn; thời gian thực tế sẽ hiện trong preflight và từng epoch.

## 3. Kiểm tra logic, tạo split và xem dữ liệu

~~~powershell
# Thuần Python, không train/backward.
& $fpnPython .\06_fpn_experiment\run_tests.py --suite logic --report .\06_fpn_experiment\checks\results\logic.json

# Quét VOC đã có, chọn/chia dữ liệu theo quota và tạo ảnh xem trước.
& $fpnPython .\06_fpn_experiment\run.py prepare
Invoke-Item .\06_fpn_experiment\splits\preview.png

# Kiểm tra split thật.
& $fpnPython .\06_fpn_experiment\run_tests.py --suite artifacts --report .\06_fpn_experiment\checks\results\artifacts.json
~~~

Bạn sẽ thấy thanh tiến trình quét ảnh, thống kê từng split và preview 8 ảnh train với ground truth. Mỗi lớp đồ vật có tối thiểu 20/5/4 ảnh trong train/val/test. Màu magenta là void; không tính loss/metric.

Đầu ra:
- splits/train.txt, val.txt, test.txt;
- source_index.json, prepared.json với thống kê và hash;
- preview.png.

Chạy lại prepare khi đã có manifest hợp lệ chỉ kiểm tra và dùng lại split. Không tạo lại split dựa trên điểm mô hình; không sao chép hoặc xóa dữ liệu demo.

## 4. Kiểm tra kỹ thuật trước train chính thức

~~~powershell
& $fpnPython .\06_fpn_experiment\run_tests.py --suite unit --report .\06_fpn_experiment\checks\results\unit.json
& $fpnPython .\06_fpn_experiment\run_tests.py --suite integration --report .\06_fpn_experiment\checks\results\integration.json
& $fpnPython -u .\06_fpn_experiment\run.py preflight --device $fpnDevice
~~~

Unit/integration có forward/backward ngắn trên dữ liệu tổng hợp để kiểm tra freeze, metric và resume; không chạy 6 lượt baseline. preflight thực hiện một batch tổng hợp **8×320×320 float32 cho từng mode**, đo thời gian/VRAM và kiểm tra deterministic thực tế. Các kiểm tra có thể mất thời gian; bạn sẽ thấy chúng chạy trong terminal.

preflight chỉ đạt khi hai nhóm unit/integration pass trên đúng mã nguồn hiện tại; lưu checks/preflight.json. Train sẽ yêu cầu bằng chứng preflight phù hợp thiết bị/môi trường/mã nguồn. Nếu thiếu VRAM hoặc có lỗi, dừng và đọc lỗi; chương trình không tự giảm batch, kích thước, LR hoặc thay BatchNorm.

Có thể chạy thêm toàn bộ test bằng --suite all; nhóm gpu chỉ phù hợp khi có CUDA. Với CPU, --suite all báo nhóm GPU bị chặn; điều này không thay cho preflight CPU và không được diễn giải là toàn bộ test pass.

## 5. Chạy lượt đầu và xem tiến trình

Đọc configs/baseline.json. Mặc định tối đa 50 epoch, patience 10 và min_delta 0.001. max_epochs có thể chọn trước lượt đầu; giá trị dùng cho cả 6 lượt được khóa cùng cấu hình và môi trường. Các tham số baseline khác được kiểm tra theo spec.

~~~powershell
# In danh sách sáu lệnh để xem; không thực thi.
& $fpnPython .\06_fpn_experiment\run.py plan --device $fpnDevice

# Chỉ train một lượt: seed 42, head-only.
& $fpnPython -u .\06_fpn_experiment\run.py train --mode head_only --seed 42 --device $fpnDevice
~~~

Terminal hiện thanh batch, các pha train/train-eval/validation và một dòng sau mỗi epoch. Ví dụ định dạng dưới đây chỉ minh họa, không phải kết quả đã đo:

~~~text
head_only | seed=42 | device=cuda:0 | epochs up to 50
Epoch 01 | loss=... | train mIoU=... | val mIoU=... | best=... | patience=0/10 | train=...s eval=...s
~~~

Đầu ra riêng cho lượt này:

~~~text
06_fpn_experiment/runs/seed_42/head_only/
  config.json
  history.json
  status.json
  best.pt
  last.pt
~~~

Train mIoU là train-eval không augmentation, cùng quy trình với validation. Test chưa được dùng trong quá trình này.

**Xem từ terminal thứ hai:**

~~~powershell
Set-Location F:\resnet18_voc_seg
$fpnPython = (Resolve-Path .\venv\Scripts\python.exe).Path
& $fpnPython .\06_fpn_experiment\run.py progress
& $fpnPython .\06_fpn_experiment\run.py progress --plot
Invoke-Item .\06_fpn_experiment\checks\progress.png
~~~

progress chỉ đọc status/history. --plot tạo ảnh từ các epoch đã lưu, không khởi động mô hình/train hoặc đọc test. Chạy lại khi muốn cập nhật ảnh.

## 6. Dừng và chạy tiếp

Nhấn Ctrl+C một lần trong terminal train. Chương trình ghi trạng thái interrupted; last.pt của epoch hoàn tất gần nhất giữ đủ model, optimizer, scheduler, RNG, dữ liệu, lịch sử và early stopping.

~~~powershell
& $fpnPython -u .\06_fpn_experiment\run.py train --mode head_only --seed 42 --device $fpnDevice --resume
~~~

Epoch đang làm dở sẽ chạy lại. Nếu bạn đã dùng --max-epochs khác 50 ở lượt đầu, dùng lại đúng giá trị/config khi resume và cho các lượt tiếp theo.

Không chạy hai tiến trình vào cùng thư mục lượt train. Nếu bị kill/mất điện, process.lock có thể còn lại: trước tiên xác nhận tiến trình cũ đã dừng; sau đó chỉ xóa đúng file khóa của lượt đó và resume, ví dụ:

~~~powershell
# Chỉ làm sau khi chắc chắn tiến trình head_only seed 42 đã dừng.
Remove-Item -LiteralPath .\06_fpn_experiment\runs\seed_42\head_only\process.lock
~~~

Không xóa checkpoint/history để cứu điểm mô hình. Lượt đã failed do NaN/Inf không được resume hoặc tự thay bằng cấu hình khác; giữ lỗi cho báo cáo. Lượt completed không train thêm khi gọi --resume.

## 7. Chạy năm lượt còn lại, từng lệnh một

Sau lượt đầu hoàn tất, chạy lần lượt và quan sát mỗi lượt:

~~~powershell
& $fpnPython -u .\06_fpn_experiment\run.py train --mode full_finetune --seed 42 --device $fpnDevice
& $fpnPython -u .\06_fpn_experiment\run.py train --mode head_only --seed 43 --device $fpnDevice
& $fpnPython -u .\06_fpn_experiment\run.py train --mode full_finetune --seed 43 --device $fpnDevice
& $fpnPython -u .\06_fpn_experiment\run.py train --mode head_only --seed 44 --device $fpnDevice
& $fpnPython -u .\06_fpn_experiment\run.py train --mode full_finetune --seed 44 --device $fpnDevice
~~~

Các lệnh trên chỉ chạy khi bạn thực thi. Mode B giữ nguyên cấu hình, kể cả khi validation dao động. experiment.lock.json giữ cấu hình chung, môi trường, code/data/weights hash; thay đổi giữa chừng sẽ được báo thay vì trộn các kết quả.

## 8. Đánh giá và tạo báo cáo

Chỉ sau khi cả sáu lượt đã kết thúc (completed hoặc failed được ghi nhận):

~~~powershell
& $fpnPython -u .\06_fpn_experiment\run.py evaluate --device $fpnDevice
& $fpnPython -u .\06_fpn_experiment\run.py report --device $fpnDevice
Invoke-Item .\06_fpn_experiment\report\curves.png
Invoke-Item .\06_fpn_experiment\report\qualitative.png
~~~

evaluate chọn best.pt theo validation, đánh giá test ở kích thước gốc và lưu results/test_results.json. Kết quả được tái sử dụng khi hash không đổi; checkpoint thay đổi sau đánh giá sẽ bị báo lỗi.

report tạo:
- REPORT.md: kết quả, epoch dừng, overfit, phân tích và hướng xử lý đề xuất;
- results.csv: metric từng seed/lớp và tài nguyên;
- curves.png: loss/mIoU/gap từng seed;
- qualitative.png: 8 ảnh gồm 4 điểm thấp và 4 điểm cao theo tiêu chí ghi rõ;
- qualitative_selection.json: ID, seed và cách chọn ảnh.

Nếu không có cặp seed hợp lệ, báo cáo ghi rõ thiếu ảnh so sánh; nếu thiếu lượt, không báo thành thí nghiệm đã đủ 6 lượt. Các hướng giải quyết trong báo cáo là đề xuất chưa chạy, không tự thay baseline.

## 9. Xem ảnh output của checkpoint đã train xong

predict.py là script riêng bên ngoài src/fpn_experiment, không đổi hash của code huấn luyện đang khóa. Nó chỉ nạp best.pt và xuất ảnh/mask, không train hoặc cập nhật bảng metric chính thức.

Với venv đã kích hoạt, chạy ở F:\resnet18_voc_seg:

~~~powershell
# Xem validation của cả hai mode, seed 42, không cần chờ đủ sáu lượt.
python -u .\06_fpn_experiment\predict.py --mode both --seed 42 --split val --device cpu
Invoke-Item .\06_fpn_experiment\results\predictions\seed_42\both\val\predictions.png

# Chỉ một mode; chọn số ảnh muốn xuất.
python -u .\06_fpn_experiment\predict.py --mode full_finetune --seed 42 --split val --device cpu --count 8

# Chỉ dùng test khi cả sáu lượt đã kết thúc.
python -u .\06_fpn_experiment\predict.py --mode both --seed 42 --split test --device cpu
Invoke-Item .\06_fpn_experiment\results\predictions\seed_42\both\test\predictions.png
~~~

Ảnh so sánh gồm ảnh gốc, ground truth và overlay dự đoán từng mode. Mỗi mode còn có ba loại ảnh: `*_mask.png` chứa ID lớp 0–6 nên gần như đen khi mở như ảnh thông thường; `*_color.png` là mask màu trên nền đen; `*_overlay.png` phủ mask màu lên ảnh gốc là ảnh để xem trực tiếp. Mặc định chọn 8 ID đầu của split đã lưu; không chọn theo điểm mô hình. Mode/seed được chọn phải đã completed. Khi xem test, giữ nguyên quy tắc không dùng test để chọn cấu hình/checkpoint hoặc đổi split.

Nếu đã xuất mask trước đây, bổ sung overlay trực tiếp từ mask, không chạy mô hình lại:

~~~powershell
python .\06_fpn_experiment\predict.py --mode both --seed 43 --split val --overlay-only
Invoke-Item .\06_fpn_experiment\results\predictions\seed_43\both\val\head_only\2007_000584_overlay.png
~~~

## Cách triển khai deterministic trên CUDA

Giữ strict deterministic, float32 và đúng toán học bilinear/CE. Nội suy bilinear và Cross-Entropy reduction được tính trên CPU khi tensor ở CUDA, rồi giữ liên kết autograd với phần mạng trên GPU. Chính sách này áp dụng chung cho hai mode (kể cả resize khi eval), được ghi trong config và in khi train; có thể tăng thời gian do truyền dữ liệu.

Lý do: PyTorch liệt kê CUDA backward của bilinear interpolation và một số loss reduction trong các phép toán có thể báo lỗi khi bật deterministic; xem [torch.use_deterministic_algorithms](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html). Chính sách backend này không đổi head, precision, loss objective, LR hoặc BatchNorm. Preflight kiểm chứng trên build PyTorch/thiết bị thực tế của bạn.

## Khi có lỗi

- Dùng đúng $fpnPython trong venv. Nếu lệnh python của phiên agent chỉ thấy MSYS hoặc báo Access denied, phân biệt giới hạn sandbox với tình trạng môi trường thực tế trước khi kết luận thiếu Python/thư viện.
- Ở terminal mới, khai báo lại $fpnPython và $fpnDevice.
- Xem traceback bằng --debug trước tên lệnh, ví dụ: run.py --debug train --mode head_only --seed 42 --device cpu.
- Unit/integration không pass hoặc report cũ: sửa nguyên nhân và chạy lại đúng hai lệnh test ở bước 4 trước preflight.
- Không sửa code, đổi môi trường, data, max_epochs hay thiết bị giữa các lượt đã khóa. Nếu cần thay đổi nghiên cứu, giữ riêng thí nghiệm hiện tại và thống nhất cấu hình mới trước khi chạy lại.
- Công cụ này không tự tải VOC/pretrained, cài thư viện, chạy preflight hoặc train khi bạn chỉ đọc tài liệu.
