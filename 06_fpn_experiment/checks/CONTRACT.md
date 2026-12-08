# Hợp đồng API cho bộ test

Đây là hợp đồng API cho implementation trong src/fpn_experiment. Các module bên dưới đã có code; kết quả test thực tế còn phụ thuộc môi trường và artifact. Không sửa spec để hợp thức hóa một implementation sai; khi đổi tên/module, cập nhật adapter/import của test mà giữ nguyên assertion hành vi.

## Quy ước chung

- Không import code demo.
- Các hàm nhận Path phải chấp nhận pathlib.Path.
- Dữ liệu mask trước transforms đã remap thành 0–6/255, dtype uint8; ảnh là PIL RGB.
- Tham số None của weights_path chỉ dùng cho kiểm tra kỹ thuật offline: không tải/nạp pretrained. Baseline phải truyền file pretrained hợp lệ đã xác minh.
- Dữ liệu nhỏ/seed khác và epoch ngắn trong integration chỉ là fixture kiểm tra, không thay đổi cấu hình 6 lượt chính.
- Ngoại lệ: ValueError cho đầu vào/config/hash không hợp lệ, FloatingPointError cho NaN/Inf khi train, FileNotFoundError khi resume file không có.
- Các trường dict dưới đây có thể có thêm metadata, nhưng giữ đúng ý nghĩa và kiểu dữ liệu.

## config

- baseline_config(mode, seed) -> dict: cấu hình đã resolve với các khóa được kiểm tra trong test_config.py. image_size là số nguyên 320; precision là float32, gradient_accumulation=1, gradient_clipping=None; betas là tuple hoặc list.
- validate_config(config): kiểm tra hợp lệ, không sửa input; max_epochs dương có thể khác 50.
- run_plan() -> list[dict]: đúng sáu cặp mode/seed theo spec.

## splits

- Record: dict gồm image_id: str và pixel_counts: dict[int, int] đếm ID VOC gốc, gồm 255 nếu có.
- make_splits(records, seed=42) -> dict[str, list[str]] với train/val/test theo quota/size spec. Không sửa records. Lọc record không có lớp mục tiêu; thiếu mẫu/ràng buộc thì ValueError, không hạ quota.
- validate_splits(splits, records, allowed_ids) -> dict[str, dict]: kiểm tra ID, size, uniqueness, overlap, eligibility và quota; thống kê từng split gồm size, image_counts và pixel_counts (7 phần tử theo ID mới), void_pixels. Một ảnh nhiều lớp được tính ở từng lớp.
- Ba artifact split thật có tên splits/train.txt, val.txt, test.txt, mỗi dòng một ID.

## randomness

- sample_seed(*, seed, epoch, image_id) -> int: kết quả ổn định giữa process/PYTHONHASHSEED, không dùng hash() phụ thuộc process hoặc RNG toàn cục.
- epoch_order(image_ids, *, seed, epoch) -> sequence[str]: permutation đủ mẫu, tái lập theo epoch, không sửa danh sách input.

## data và transforms

- data.remap_mask(mask_numpy) -> numpy.ndarray: mask ID mới uint8, không sửa input.
- transforms.apply_train_transform(image, mask, parameters) -> dict với image: float32 tensor 3×320×320 và target: int64 tensor 320×320. Thực hiện pipeline resize/scale/pad/crop/flip/normalize theo parameters gồm scale, top, left, flip. Đây là hàm dùng để áp dụng/replay cùng phép biến đổi cho ảnh/mask.
- transforms.sample_train_parameters(*, seed, epoch, image_id, attempt=0) -> dict gồm scale, top, left, flip. attempt tạo mẫu thử lại có thể tái lập.
- transforms.train_transform(image, mask, *, seed, epoch, image_id) -> dict gồm image, target, used_fallback: bool. Gọi sample_train_parameters cho các attempt; crop toàn void phải thử lại hữu hạn theo spec rồi fallback resize/normalize không augmentation.
- transforms.eval_transform(image, mask, *, image_id) -> dict gồm image, target (mask int64 ở kích thước gốc), original_size: (H,W), image_id. Không augmentation.
- data.collate_eval(items) -> dict gồm images: N×3×320×320, targets: list[Tensor H×W], image_ids: list[str]. Không pad/resize target gốc.

## model

- build_model(*, mode, seed, weights_path) -> torch.nn.Module, có thuộc tính backbone và head là nn.Module.
- model.extract_features(images) -> tuple/list (C1,C2,C3,C4), đúng channel/stride spec.
- model.head(features) -> logits stride 4; model(images) -> logits kích thước input.
- Gọi train() sau eval() vẫn giữ freeze và trạng thái BatchNorm backbone đúng mode. Cùng seed/weights_path tạo cùng trọng số ban đầu cho cả hai mode.

## metrics

- SegmentationMetrics(num_classes=7, ignore_index=255) có update(prediction, target), compute(), confusion (tensor hàng GT, cột prediction).
- compute() -> dict iou (7 float hoặc None), miou (float hoặc None), pixel_accuracy (float hoặc None), valid: bool. Union 0 làm miou không hợp lệ; không có pixel hợp lệ thì accuracy=None.
- restore_logits(logits: Tensor 7×h×w, *, size: (H,W)) -> Tensor 7×H×W, bilinear align_corners=False trước argmax.
- cross_entropy_sum(logits: Tensor 7×H×W, target: Tensor H×W) -> (loss_sum_tensor, valid_pixel_count), bỏ qua 255; loss giữ computational graph.

## stopping

- EarlyStopping(patience, min_delta), update(*, epoch, val_miou) -> dict save_best: bool, should_stop: bool.
- state_dict()/load_state_dict(state): giữ best_epoch, best_miou, significant_best và bad_epochs, cùng cấu hình cần để resume.
- Epoch dùng số nguyên bắt đầu từ 1; checkpoint trước epoch đầu có thể ghi epoch=0.
- Mốc significant_best dùng cho patience; best_miou thực tế dùng chọn checkpoint. Nonfinite metric phải báo lỗi trước khi sửa state.

## training

- build_optimizer(model, config) -> AdamW đúng parameter groups.
- build_scheduler(optimizer, config) -> CosineAnnealingLR với T_max=max_epochs, eta_min=0.
- train_epoch(model, batches, *, optimizer, device) -> dict loss, valid_pixels. Batch gồm images tensor và targets tensor N×H×W. Xử lý mọi batch kể cả batch cuối; NaN/Inf ở loss/gradient phải dừng trước optimizer.step của batch đó; NaN/Inf trong parameter sau step cũng phải phát hiện và báo lỗi, không tiếp tục lượt chạy.
- evaluate(model, batches, *, device) -> dict loss, valid_pixels, miou cùng metric phụ. Batch có images và targets là danh sách mask gốc; image_ids là metadata tùy chọn. Dùng eval/no_grad, giữ nguyên trọng số/buffers. Trainer chịu trách nhiệm gọi lại train() theo mode khi bắt đầu epoch tiếp theo.

## checkpoint

- save_checkpoint(path, *, model, optimizer, scheduler, stopper, epoch, config, source_hashes, data_generator).
- load_checkpoint(path, *, model, optimizer, scheduler, stopper, expected_config, expected_source_hashes, data_generator) -> int: epoch đã hoàn tất.
- File là checkpoint PyTorch có model, optimizer, scheduler, stopper, epoch, config, source_hashes, rng, data_generator. rng lưu Python/NumPy/PyTorch CPU và CUDA nếu dùng.
- Kiểm tra config/hash trước khi sửa bất kỳ trạng thái được nạp nào. File không tồn tại không được biến thành một lượt mới.
- Ghi file tạm cùng thư mục rồi os.replace vào đích; lỗi replace phải được báo và giữ nguyên checkpoint cũ.

## reporting

- summarize(rows) -> dict với complete: bool, modes: dict, paired: dict.
- Row: seed, mode, status, test_miou; chỉ status=completed với giá trị hữu hạn mới là kết quả hợp lệ. Cặp mode/seed trùng phải báo lỗi.
- modes[mode] có n, mean, std; paired có deltas: dict[int, float], mean, std. Delta=B−A chỉ ghép cùng seed và cùng trạng thái hợp lệ.
- std là SD mẫu ddof=1; dưới 2 mẫu thì None, không ghi 0. complete=True chỉ khi đủ sáu lượt hợp lệ cho đúng ba seed baseline.
- Lượt failed hoặc thiếu seed vẫn được báo thiếu, không loại seed ngoại lệ để cải thiện bảng kết quả.
