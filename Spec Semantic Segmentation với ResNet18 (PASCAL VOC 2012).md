# Spec: Segmentation đồ vật trong nhà với ResNet18 (PASCAL VOC 2012)

Bài toán: semantic segmentation 6 loại đồ vật trong nhà (cộng background = 7 lớp), dùng ResNet18 pretrained ImageNet-1k, so sánh train chỉ head (frozen backbone) với train toàn mạng trên 200 ảnh.

## 1. Mục tiêu

- Giữ nguyên kiến trúc ResNet18, chỉ thay head cho bài toán segmentation đồ vật.
- Train trên bộ nhỏ 200 ảnh theo 2 chế độ rồi so sánh:
  1. **Mode A (head-only)**: freeze toàn bộ ResNet18, chỉ train head.
  2. **Mode B (full fine-tune)**: train lại toàn bộ mạng.
- Trả lời: với rất ít dữ liệu, freeze hay fine-tune cho mIoU cao hơn, và mức overfit khác nhau ra sao.

## 2. Phạm vi

**Trong phạm vi**: segmentation 6 lớp đồ vật trong nhà của PASCAL VOC 2012, một backbone (ResNet18), hai mode A và B cùng điều kiện.

**Ngoài phạm vi**: các lớp con người, động vật, phương tiện; object detection và classification (làm ở spec riêng); instance segmentation; tối ưu đạt SOTA.

**Nguồn chuẩn để triển khai**: spec này. Code và kết quả hiện có là demo, không dùng làm baseline hoặc ràng buộc kiến trúc/cấu hình cho thí nghiệm mới. Tái sử dụng dữ liệu VOC gốc đã tải trong `01_raw_data/VOCdevkit/VOC2012`; tạo lại bộ dữ liệu con và split theo spec, không tải lại VOC nếu dữ liệu gốc đầy đủ. Giữ riêng dữ liệu/kết quả demo và kết quả thí nghiệm mới.

**Giai đoạn hiện tại**: chỉ triển khai và chạy head FPN cho hai mode A/B. Head đơn giản không có skip connection được hoãn đến khi cần; không phải điều kiện hoàn thành giai đoạn này.

## 3. Dữ liệu

**Nguồn**: PASCAL VOC 2012, tập Segmentation (ảnh trong `JPEGImages`, mask trong `SegmentationClass`).

**Lớp mục tiêu**: nhóm "Đồ vật trong nhà" của VOC, gồm 6 lớp, cộng background thành 7 lớp.

| ID mới | Lớp | ID gốc trong VOC |
| --- | --- | --- |
| 0 | Background (mọi thứ còn lại, kể cả người, động vật, phương tiện) | 0 và 14 lớp khác |
| 1 | Bottle | 5 |
| 2 | Chair | 9 |
| 3 | Dining table | 11 |
| 4 | Potted plant | 16 |
| 5 | Sofa | 18 |
| 6 | TV/Monitor | 20 |

Pixel viền đối tượng (giá trị 255) giữ nguyên là void, bỏ qua khi tính loss và metric.

**Bộ dữ liệu con (200 ảnh)**

- Chỉ chọn ảnh chứa ít nhất một trong 6 lớp mục tiêu từ danh sách `ImageSets/Segmentation/train.txt` của VOC2012; không lấy từ `trainval.txt` hoặc tập val chính thức. Test ở đây là tập test nội bộ của thí nghiệm.
- Chọn và chia ngẫu nhiên có ràng buộc với `split_seed=42`: đúng 140 train, 30 val, 30 test, tổng cộng 200 ảnh khác nhau. Đây là 200 ảnh cho toàn bộ thí nghiệm, trong đó chỉ 140 ảnh dùng cập nhật trọng số.
- Mỗi lớp đồ vật xuất hiện trong ít nhất **20 ảnh train, 5 ảnh val và 4 ảnh test**. Một ảnh có nhiều lớp được tính cho từng lớp xuất hiện trong mask; không áp dụng thêm ngưỡng diện tích để loại vật nhỏ. Background không có quota số ảnh riêng.
- Lưu danh sách ID ảnh ra ba file split, cấu hình chọn mẫu và thống kê số ảnh/số pixel theo lớp cho từng split. Kiểm tra đủ quota, ảnh/mask tương ứng và không trùng ID giữa các split trước khi train. Không tự giảm quota nếu không tạo được split hợp lệ; báo rõ lớp thiếu mẫu.
- Dùng cùng một bộ split cố định cho cả hai mode và tất cả seed huấn luyện. Không đổi split dựa trên kết quả mô hình.

**Tiền xử lý chung**

- Đọc ảnh RGB dạng float trong [0, 1]; đọc mask theo chỉ số lớp, remap về 0–6 và giữ nguyên 255. Lưu kích thước gốc `(H, W)` của từng ảnh.
- Khi resize ảnh, dùng bilinear có antialias; mask chỉ dùng nearest-neighbor. Mọi phép biến đổi hình học của ảnh và mask phải dùng cùng tham số.
- Chuẩn hóa ở bước cuối theo ImageNet: mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)`.

**Pipeline train, theo đúng thứ tự**

1. Resize ảnh và mask về 320×320. Đây là resize trực tiếp về hình vuông, không giữ tỷ lệ khung hình; áp dụng nhất quán cho cả hai mode.
2. Lấy scale `s` phân bố đều trong [0.75, 1.25], resize về cạnh `floor(320 × s + 0.5)`.
3. Nếu cạnh nhỏ hơn 320, pad bên phải và phía dưới cho đủ 320×320. Pad ảnh bằng mean ImageNet trong không gian [0, 1] (thành 0 sau chuẩn hóa), pad mask bằng 255 để không tính loss.
4. Random crop 320×320; tọa độ góc trên trái lấy đều trên các vị trí hợp lệ.
5. Horizontal flip với xác suất 0.5, rồi chuẩn hóa ảnh.

Không bắt buộc crop chứa foreground; không loại crop chỉ có background. Nếu crop chỉ có pixel 255, thử lại scale/crop tối đa 10 lần bằng RNG dữ liệu; nếu vẫn không có pixel hợp lệ, dùng resize 320×320 và chuẩn hóa, không augmentation cho mẫu đó, đồng thời ghi số lần fallback.

**Pipeline đánh giá (train-eval/val/test)**

- Resize ảnh cố định về 320×320 rồi chuẩn hóa; không random scale, crop, flip hoặc padding. Giữ nguyên mask ground truth ở kích thước gốc để tính loss/metric.
- `train-eval` dùng toàn bộ 140 ảnh train với pipeline đánh giá này, tách khỏi lượt train có augmentation. Không cập nhật trọng số hoặc thống kê BatchNorm khi đánh giá.
- Logits được đưa về kích thước gốc theo quy tắc ở mục 6; không resize ground truth xuống 320×320 để tính metric.

## 4. Kiến trúc mô hình

**Backbone**: ResNet18 pretrained ImageNet-1k (khoảng 1,28 triệu ảnh, 1000 lớp), dùng trọng số `ResNet18_Weights.IMAGENET1K_V1`, bỏ `avgpool` và `fc` gốc, không sửa cấu trúc. Lấy bốn đầu ra trung gian cho head: `layer1` (stride 4, 64 kênh), `layer2` (stride 8, 128 kênh), `layer3` (stride 16, 256 kênh) và `layer4` (stride 32, 512 kênh).

**Segmentation head** (phần duy nhất được thay): decoder kiểu FPN rút gọn, cộng các đặc trưng mức thấp của backbone vào đường upsample (skip connection).

1. Lateral: mỗi đầu ra `layer1` đến `layer4` qua conv 1×1 để đưa về 128 kênh.
2. P4 = lateral của `layer4` (lưới 10×10 với ảnh 320×320).
3. P3 = Conv 3×3 + BatchNorm + ReLU của (lateral `layer3` + upsample bilinear ×2 của P4), lưới 20×20.
4. P2 = tương tự với `layer2` và P3, lưới 40×40.
5. P1 = tương tự với `layer1` và P2, lưới 80×80 (stride 4).
6. Dropout 0,1, rồi Conv 1×1, 128 → 7.
7. Bilinear upsample ×4 về kích thước đầu vào mạng 320×320. Việc đưa logits về kích thước ảnh VOC gốc là bước đánh giá riêng.

Các Conv 3×3 trong head có stride 1, padding 1, không bias vì có BatchNorm; lateral và classifier Conv 1×1 có bias. Head dùng `Dropout(p=0.1)`; BatchNorm dùng `eps=1e-5`, `momentum=0.1`, có affine và theo dõi running statistics. Mọi upsample logits/feature dùng bilinear với `align_corners=False`; trong head ưu tiên truyền kích thước đích từ feature tương ứng để phép cộng luôn khớp kích thước.

Ghi chú: các skip connection cộng element-wise (không concat) để head nhẹ, khoảng 0,57 triệu tham số so với khoảng 11,2 triệu của backbone. Skip connection nằm hoàn toàn trong head, backbone vẫn giữ nguyên nên đúng ràng buộc "chỉ thay head". Mask ra ở stride 4 thay vì stride 32, giúp vật nhỏ và mảnh như bottle giữ được chi tiết. Head này dùng chung cho cả Mode A và Mode B. Head đơn giản không có skip connection (conv 3×3 512 → 256, BatchNorm, ReLU, dropout, conv 1×1 → 7, upsample ×32) chỉ là hướng đối chứng cho giai đoạn sau ở mục 5.

### Luồng dữ liệu (train và suy luận)

Kích thước tensor dưới đây tính cho một ảnh 320×320 với head có skip connection; N là số ảnh trong batch, 7 là số lớp.

1. **Ảnh vào**: N×3×320×320, đã chuẩn hóa theo mean/std của ImageNet.
2. **Backbone ResNet18**: ra bốn feature map C1 N×64×80×80, C2 N×128×40×40, C3 N×256×20×20, C4 N×512×10×10. Mỗi ô của C4 là vector 512 chiều; stride 32 mô tả khoảng cách giữa các vị trí lấy mẫu trên ảnh đầu vào, không phải kích thước receptive field. Không dùng `avgpool`, vì gộp lưới thành một vector chỉ phù hợp classification và làm mất thông tin vị trí.
3. **Lateral 1×1**: đưa C1 đến C4 về cùng 128 kênh.
4. **Top-down**: P4 = lateral(C4), N×128×10×10. Với mỗi mức tiếp theo, upsample bilinear ×2 mức trên, cộng với lateral của mức hiện tại, qua Conv 3×3 + BatchNorm + ReLU, ra P3 (20×20), P2 (40×40), P1 (80×80).
5. **Classifier**: dropout, Conv 1×1 trên P1 ra logits N×7×80×80 (mỗi ô có 7 điểm số, mỗi lớp một điểm).
6. **Upsample bilinear ×4**: logits N×7×320×320, mỗi pixel có 7 điểm số.
7. **Khi train**: so logits với mask ground truth (N×320×320, giá trị 0 đến 6, hoặc 255 là void) bằng Cross-Entropy với `ignore_index=255`, rồi backward. Mode A chỉ cập nhật head, Mode B cập nhật cả backbone.
8. **Khi suy luận/đánh giá**: với từng ảnh, resize logits 7×320×320 bằng bilinear (`align_corners=False`) về 7×H×W theo kích thước gốc, rồi mới `argmax` theo chiều kênh để tạo mask H×W có giá trị 0–6. Không resize mask đã argmax để tính metric.
9. **Hiển thị**: dùng chính mask H×W nói trên, gán mỗi lớp một màu cố định và chồng lên ảnh gốc. Dùng chung một bảng màu cho ground truth và cả hai mode; pixel void của ground truth được phân biệt rõ trong ảnh minh họa.

## 5. Thiết lập thí nghiệm

| Hạng mục | Mode A: Head-only | Mode B: Full fine-tune |
| --- | --- | --- |
| Backbone | Frozen (`requires_grad=False`) | Trainable |
| BatchNorm của backbone | `eval()` (giữ thống kê ImageNet) | `train()` |
| Head | Khởi tạo ngẫu nhiên, trainable | Khởi tạo ngẫu nhiên, trainable |
| Optimizer | AdamW | AdamW |
| Learning rate | Head 1e-3 | Head 1e-3, backbone 1e-4 |
| Weight decay | 1e-4 | 1e-4 |
| Scheduler | Cosine | Cosine |

AdamW dùng `betas=(0.9, 0.999)`, `eps=1e-8`; áp dụng weight decay cho mọi tham số trainable trong các nhóm tương ứng. Cosine dùng `eta_min=0`, cập nhật một lần sau mỗi epoch huấn luyện. Baseline dùng float32, không AMP, gradient clipping hoặc gradient accumulation. Batch size 8, `drop_last=False` cho cả hai mode; batch cuối của 140 ảnh có 4 ảnh. Ghi các giá trị này trong cấu hình, không thay đổi âm thầm giữa các lượt chạy.

**Giữ cố định cho cả hai mode**: cùng split, batch size 8, cùng augmentation, loss, các seed huấn luyện, kích thước ảnh 320×320 và quy tắc dừng. Không bắt buộc hai mode chạy cùng số epoch thực tế.

**Ngân sách epoch và early stopping**:

- `max_epochs=50` là giới hạn mặc định có thể cấu hình trước thí nghiệm, không phải yêu cầu chạy đủ 50 epoch. Nếu đổi giới hạn, áp dụng cùng giới hạn cho hai mode và ghi vào cấu hình/báo cáo.
- Dừng sớm theo val mIoU của 7 lớp: `patience=10` epoch liên tiếp không có cải thiện đáng kể, `min_delta=0.001` trên thang mIoU 0–1 (0,1 điểm phần trăm). Mốc cải thiện đáng kể chỉ cập nhật khi val mIoU vượt mốc đó hơn `min_delta`.
- Luôn lưu checkpoint có val mIoU cao nhất thực tế, kể cả khi mức tăng nhỏ hơn `min_delta`; checkpoint tốt nhất và bộ đếm patience phục vụ hai mục đích khác nhau.
- Khởi tạo mốc early stopping bằng val mIoU hữu hạn đầu tiên; đặt lại bộ đếm về 0 khi có cải thiện đáng kể. Khi val mIoU bằng checkpoint tốt nhất thì giữ checkpoint ở epoch sớm hơn.
- Scheduler Cosine dùng `T_max=max_epochs`, chạy theo epoch; không đổi lịch giữa chừng khi val dao động hoặc khi sắp early stop.
- Ghi lại epoch dừng, lý do dừng, epoch tốt nhất, train/val loss và val mIoU. Báo cáo phải phân tích việc ngừng cải thiện và đề xuất hướng xử lý dựa trên đường cong/IoU từng lớp; không tự áp dụng các đề xuất làm thay đổi baseline.

**Loss**: Cross-Entropy với `ignore_index=255`, không class weight trong baseline. Khi background lấn át lớp nhỏ, ghi nhận và đề xuất biến thể có class weight trong báo cáo; chỉ chạy thành thí nghiệm phụ riêng khi triển khai phần mở rộng, không thay thế baseline.

**Độ tin cậy**: chạy mỗi mode với 3 seed huấn luyện `42, 43, 44`, báo cáo kết quả từng seed, trung bình và độ lệch chuẩn, vì 30 ảnh test cho kết quả một lần chạy rất nhiễu. Seed huấn luyện không thay đổi split. Với mỗi seed, hai mode bắt đầu từ cùng trọng số backbone pretrained và cùng trọng số head khởi tạo; dùng cùng thứ tự mẫu và augmentation theo seed để so sánh theo cặp. Tổng cộng giai đoạn FPN có **6 lượt train**.

**Tái lập và tiếp tục sau gián đoạn**:

- Lưu phiên bản Python, PyTorch, torchvision, NumPy, Pillow, CUDA/cuDNN và driver, hệ điều hành, GPU/VRAM hoặc CPU; kèm cấu hình đầy đủ, mã nguồn/định danh phiên bản code, file split và SHA-256 của split/trọng số pretrained. Ghi cả cài đặt deterministic và số worker DataLoader.
- Seed Python, NumPy và PyTorch (CPU/CUDA). Dùng generator riêng cho thứ tự mẫu; augmentation được xác định bằng seed huấn luyện, epoch và ID ảnh theo cách ổn định qua các process. Không dùng RNG chung với khởi tạo/dropout của mô hình; seed worker cũng phải được thiết lập. Hai mode phải có cùng dữ liệu/augmentation ở các epoch cùng chạy, kể cả khi resume.
- Bật chế độ deterministic của PyTorch, tắt cuDNN benchmark và cấu hình backend liên quan trước khi chạy. Nếu gặp phép toán không hỗ trợ deterministic, ghi rõ và xử lý trước thí nghiệm; không âm thầm chuyển sang chế độ khác ở một mode. Tái lập được kiểm tra trên cùng môi trường/phần cứng; không cam kết bitwise giữa các nền tảng khác nhau.
- Lưu `best.pt` cho đánh giá và `last.pt` để resume. `last.pt` được ghi sau khi hoàn tất epoch, gồm trọng số và buffers của mô hình, optimizer, scheduler, epoch đã hoàn tất, checkpoint/val mIoU tốt nhất, mốc/bộ đếm early stopping, trạng thái RNG và generator dữ liệu, cấu hình cùng hash split/trọng số nguồn.
- Khi gián đoạn ở giữa epoch, quay lại `last.pt` của epoch hoàn tất gần nhất và chạy lại epoch dang dở; không dùng trạng thái cập nhật một phần. Resume giữ nguyên cấu hình và lịch LR; kiểm tra hash/cấu hình trước khi nạp, không ghi lặp lịch sử epoch. Gián đoạn kỹ thuật có thể resume; lỗi NaN/Inf vẫn theo quy tắc thất bại bên dưới.
- Kiểm tra môi trường và khả năng chạy batch size 8, ảnh 320×320 trước 6 lượt chính. Nếu thiếu VRAM thì ghi rõ phần bị chặn và đề xuất cấu hình chung cho cả hai mode; không tự giảm batch size/kích thước ảnh, bật AMP hoặc thay BatchNorm riêng cho một mode.

**Thí nghiệm đối chứng về head (hoãn)**: khi cần mở rộng, chạy thêm head đơn giản (không skip connection, stride 32) ở cả hai mode, cùng cấu hình còn lại, để đo skip connection tăng mIoU bao nhiêu, đặc biệt ở lớp bottle. Chưa triển khai/chạy ở giai đoạn hiện tại; không dùng thí nghiệm này làm điều kiện bàn giao FPN.

**Giữ nguyên baseline khi Mode B bất ổn**: Mode B luôn train toàn bộ backbone và head, bao gồm BatchNorm backbone ở `train()` khi huấn luyện; lúc validation/test toàn mô hình ở `eval()` như thông thường. Không tự freeze BatchNorm, giảm learning rate hoặc chọn một cấu hình đã điều chỉnh để thay kết quả ban đầu. Dao động hữu hạn được ghi nhận và tiếp tục theo quy tắc dừng chung. Nếu loss/gradient/parameter có NaN hoặc Inf, dừng lượt chạy và đánh dấu thất bại; giữ log và checkpoint hợp lệ trước đó để chẩn đoán, không dùng chúng như kết quả của một lượt chạy hoàn tất. Các hướng khắc phục chỉ được đề xuất trong báo cáo hoặc chạy riêng trong giai đoạn mở rộng.

## 6. Đánh giá

**Metric chính**: mIoU trên tập test, trung bình IoU của 7 lớp, bỏ qua pixel 255. Chọn checkpoint theo val mIoU.

**Quy tắc loss và metric**:

- Đánh giá bằng `eval()` và không tính gradient. Với từng ảnh, đưa logits về kích thước ground truth gốc bằng bilinear với `align_corners=False`, rồi mới argmax. Tính Cross-Entropy đánh giá từ logits cùng kích thước gốc, bỏ qua 255.
- Cộng confusion matrix 7×7 trên toàn bộ split, hàng là ground truth, cột là dự đoán; loại pixel có ground truth 255 trước khi cộng. Với lớp c, `IoU_c = TP_c / (TP_c + FP_c + FN_c)`; mIoU là trung bình 7 IoU, pixel accuracy là tổng đường chéo chia tổng số pixel hợp lệ. Không lấy trung bình mIoU của từng ảnh hoặc từng batch.
- Nếu một lớp có union bằng 0 trên toàn split, ghi IoU là N/A và đánh dấu mIoU 7 lớp không hợp lệ để kiểm tra dữ liệu; không tự chuyển sang trung bình ít lớp hơn. Mỗi split phải có pixel hợp lệ của đủ 7 lớp khi kiểm tra trước train.
- Loss mỗi epoch/split được tính bằng tổng Cross-Entropy của các pixel hợp lệ chia tổng số pixel hợp lệ, không trung bình không trọng số các batch. Ghi riêng `train_aug_loss` khi train có augmentation và `train_eval_loss`, `val_loss` khi đánh giá không augmentation.
- Sau mỗi epoch, chạy train-eval và validation, ghi `train_eval_mIoU`, `val_mIoU` cùng loss. Đo overfit bằng `train_eval_mIoU - val_mIoU` và `val_loss - train_eval_loss` tại cùng epoch, đặc biệt epoch của checkpoint tốt nhất; không dùng train_aug_loss để so trực tiếp khoảng cách loss với validation.
- Chỉ validation quyết định checkpoint và early stopping. Đánh giá test sau khi hoàn tất các lượt huấn luyện và khóa cấu hình, dùng checkpoint tốt nhất của từng lượt hợp lệ; không dùng test để chọn epoch, seed, cấu hình hoặc đổi split.

**Metric phụ**

- IoU từng lớp (6 đồ vật + background), pixel accuracy.
- Số tham số trainable, thời gian mỗi epoch, bộ nhớ GPU đỉnh.
- Đường cong train_aug_loss, train_eval_loss, val_loss, train_eval_mIoU và val_mIoU theo epoch để thấy overfit.
- Thời gian huấn luyện mỗi epoch chỉ tính lượt train có augmentation; ghi riêng thời gian train-eval, validation và tổng thời gian toàn lượt chạy. Đồng bộ GPU trước/sau đo thời gian; reset bộ đếm bộ nhớ trước lượt chạy và báo đỉnh bộ nhớ tensor GPU được cấp phát, kèm thiết bị/precision. Trên CPU, VRAM ghi N/A.

**Kết quả cần so sánh A và B**: bảng mIoU từng seed, trung bình ± độ lệch chuẩn mẫu (`ddof=1`) qua 3 seed hoàn tất, chênh lệch test mIoU `B - A` theo từng cặp seed và trung bình ± độ lệch chuẩn mẫu của chênh lệch, khoảng cách train/val, và lưới ảnh định tính (ảnh gốc, ground truth, dự đoán A, dự đoán B; ít nhất 8 ảnh gồm cả ca tốt và ca hỏng). Nếu thiếu lượt hợp lệ, báo số lượt và kết quả hiện có, không trình bày trung bình thiếu seed như kết quả đầy đủ 3 seed.

**Quy tắc kết luận**: cho phép kết luận một mode có kết quả cao hơn trong thí nghiệm này hoặc chưa thấy khác biệt rõ khi mức chênh nhỏ/không nhất quán giữa các seed. Không bắt buộc phải có mode thắng, không suy ra quan hệ nhân quả từ đường cong hoặc khẳng định ý nghĩa thống kê chỉ từ 3 seed. Kết luận giới hạn ở bộ 200 ảnh, một split cố định và cấu hình đã chạy; 3 seed đo biến thiên huấn luyện, không đo độ nhạy với cách chia dữ liệu hoặc khả năng tổng quát trên toàn VOC. Các giả thuyết giải thích phải gắn với bằng chứng loss, gap, IoU từng lớp và ảnh định tính.

## 7. Sản phẩm bàn giao

- Code train/eval có tham số `--mode head_only|full_finetune`.
- File split cố định và thống kê dữ liệu.
- `best.pt` của mỗi mode cho từng seed hoàn tất và `last.pt` phục vụ resume, kèm cấu hình, thông tin môi trường/hash nguồn, lịch sử chạy và trạng thái các lượt thất bại nếu có.
- Bảng kết quả, đường cong huấn luyện, ảnh định tính.
- Báo cáo ngắn: kết luận A vs B trên cấu hình ban đầu, lỗi thường gặp, trạng thái từng lượt chạy, phân tích early stopping và bước tiếp theo. Khi không cải thiện, đề xuất hướng xử lý cụ thể theo bằng chứng (ví dụ overfit, thiếu mẫu/lớp nhỏ, mất cân bằng lớp hoặc tối ưu chưa ổn định); phân biệt rõ đề xuất chưa chạy với kết quả đã đo.

## 8. Tiêu chí hoàn thành

- Hoàn tất 6 lượt FPN (2 mode × 3 seed), dừng theo cùng quy tắc, kết quả tái lập được với split và seed cố định. Nếu có lượt thất bại do NaN/Inf thì báo rõ phần thí nghiệm chưa hoàn tất, không tự loại seed hoặc đổi cấu hình để đạt tiêu chí.
- Có bảng so sánh mIoU đầy đủ, chênh lệch theo cặp seed, phân tích overfit/early stopping và kết luận có căn cứ; chấp nhận kết luận chưa thấy khác biệt rõ.
- Backbone và head được tách riêng; cấu hình, split, checkpoint và kết quả của hai mode tái lập được. Khả năng triển khai classification/detection không thuộc tiêu chí hoàn thành giai đoạn segmentation này.
- Kiểm tra trước các lượt chính: mapping/void và split hợp lệ; logits đúng kích thước; Mode A giữ nguyên cả tham số/buffers backbone sau bước train, Mode B nhận gradient/cập nhật backbone; metric đúng trên ví dụ kiểm chứng nhỏ; lưu/nạp checkpoint và resume từ mốc epoch hoạt động. Kết quả kiểm tra được lưu riêng với baseline.

## 9. Lưu ý khi thực thi

Gặp các tình huống dưới đây, người thực hiện tự xử lý theo cột "Cách xử lý" và ghi lại vào báo cáo. Thay đổi nào ngoài bảng thì hỏi lại trước khi làm.

| Tình huống | Cách xử lý | Ghi lại trong báo cáo |
| --- | --- | --- |
| Sai nguồn ảnh hoặc trùng ID giữa train/val/test nội bộ | Chỉ dùng ID thuộc VOC Segmentation train chính thức; kiểm tra không trùng ID giữa ba file split và đủ quota từng lớp trước khi train | Ba file split, nguồn ID, thống kê từng lớp và kết quả kiểm tra |
| Mode B có val mIoU dao động hơn 5 điểm phần trăm giữa các epoch liên tiếp nhưng các giá trị vẫn hữu hạn | Giữ cấu hình ban đầu, tiếp tục theo quy tắc early stopping chung; không freeze BatchNorm hoặc giảm LR | Epoch dao động, đường cong, cấu hình ban đầu và giả thuyết nguyên nhân; đề xuất khắc phục cho thí nghiệm sau |
| Bất kỳ mode nào có loss/gradient/parameter NaN hoặc Inf | Dừng lượt chạy, đánh dấu thất bại, giữ log/checkpoint hợp lệ để chẩn đoán; không thay bằng kết quả của cấu hình khác | Mode/seed/epoch lỗi, bằng chứng, phần kết quả còn thiếu và hướng khắc phục đề xuất |
| Val mIoU không cải thiện đáng kể trong 10 epoch liên tiếp | Early stop, đánh giá checkpoint có val mIoU cao nhất nếu lượt chạy hợp lệ; không chỉnh cấu hình baseline giữa chừng | Epoch tốt nhất/epoch dừng, train/val gap, IoU từng lớp, nguyên nhân nghi ngờ và đề xuất xử lý |
| Background chiếm đa số pixel, pixel accuracy cao nhưng IoU lớp nhỏ gần 0 | Báo mIoU làm số chính; giữ loss baseline và đề xuất class weight thành thí nghiệm phụ riêng | IoU từng lớp, thống kê pixel và đề xuất cách tính weight từ tập train |
| Một lớp có IoU gần 0 ở cả hai mode | Kiểm tra số ảnh và pixel của lớp đó trong train, xem ảnh dự đoán; không đổi split để cứu lớp đó | Nguyên nhân nghi ngờ (ít mẫu, vật nhỏ, nhầm lớp) kèm ảnh ví dụ |
| Kết quả một seed chênh lớn so với hai seed còn lại | Không loại seed đó, báo cáo đủ 3 seed | Kết quả từng seed, trung bình ± độ lệch chuẩn |
| Mất điện, tiến trình dừng hoặc gián đoạn kỹ thuật | Resume từ last.pt của epoch hoàn tất gần nhất với cùng cấu hình/RNG; chạy lại epoch dang dở nếu có | Mốc resume, cấu hình/hash đã kiểm tra và các epoch chạy lại |
| Thiếu VRAM hoặc môi trường không đáp ứng cấu hình baseline | Dừng lượt kiểm tra, ghi nhận trở ngại và đề xuất phương án áp dụng chung cho hai mode trước thí nghiệm chính | Thiết bị, cấu hình đã thử, lỗi và đề xuất; không thay thế bằng kết quả chạy khác cấu hình |
