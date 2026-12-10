# Khảo sát chuyển giao đặc trưng ResNet50 cho phân đoạn ngữ nghĩa đồ vật

## I. Introduction

Mạng nơ-ron tích chập (CNN) trích xuất đặc trưng từ ảnh qua nhiều tầng, tạo ra các bản đồ đặc trưng có độ phân giải và mức độ ngữ nghĩa khác nhau. Vậy có thể tận dụng các đặc trưng đã học bằng cách chỉ thay head đầu ra cho một nhiệm vụ mới hay không?

Trong bài tập này, chúng tôi sử dụng một mạng ResNet pretrained để phân đoạn đồ vật trong ảnh.

## II. Experiments

Chúng tôi sử dụng ResNet50 kết hợp Semantic FPN, khởi tạo backbone, FPN và nhánh semantic từ checkpoint Panoptic FPN pretrained trên COCO; lớp dự đoán cuối được khởi tạo mới cho bảy lớp. Bộ dữ liệu được chọn từ các tập train và val công khai của PASCAL VOC 2012, gồm 760 ảnh với sáu lớp đồ vật: **bottle, chair, dining table, potted plant, sofa và TV/monitor**. Các lớp ngoài sáu lớp này được gộp vào background, tạo thành bài toán bảy lớp; nhãn 255 được bỏ qua. Dữ liệu được chia thành **700 ảnh train, 30 ảnh validation và 30 ảnh test nội bộ**; mỗi ảnh có mask nhãn tương ứng.

<p align="center">
  <img src="./assets/voc_examples.png" width="900" alt="Hai ảnh VOC 2012 và mask chuẩn phủ màu, minh họa sáu lớp đồ vật cùng vùng bỏ qua" />
  <br>
  <em>Hình 1. Ảnh mẫu từ bộ dữ liệu và mask chuẩn tương ứng. Mỗi màu biểu diễn một lớp; màu hồng tím là vùng bỏ qua, nền giữ nguyên màu ảnh.</em>
</p>

Ảnh được giữ kích thước gốc và thêm padding khi ghép batch. Tập train sử dụng lật ngang và ColorJitter nhẹ; trước khi vào mạng, ảnh được chuyển sang BGR và chuẩn hóa theo checkpoint COCO. Hai chế độ được so sánh trên cùng dữ liệu: **A**, đóng băng ResNet50 và huấn luyện FPN cùng semantic head; **B**, fine-tune cả backbone và head. FrozenBN trong backbone được giữ cố định ở cả hai chế độ. Cả hai dùng AdamW, seed 42, batch tối đa 8 ảnh và tối đa 50 epoch, có early stopping theo validation mIoU.

Độ chính xác phân đoạn được đánh giá bằng IoU giữa mask dự đoán và mask chuẩn:

$$
IoU_c = \frac{TP_c}{TP_c + FP_c + FN_c}.
$$

| Metric | Cách tính và ý nghĩa |
| :--- | :--- |
| **mIoU** | Trung bình IoU của bảy lớp, mỗi lớp có trọng số bằng nhau; dùng để chọn checkpoint tốt nhất trên validation. |
| **fwIoU** | Trung bình IoU có trọng số theo tỷ lệ pixel của từng lớp trong mask chuẩn; lớp có nhiều pixel đóng góp nhiều hơn. |

fwIoU được tính trên cả bảy lớp, bao gồm background:

$$
\mathrm{fwIoU} = \sum_{c=0}^{6} \frac{n_c}{N} \, \mathrm{IoU}_c,
\qquad N = \sum_{c=0}^{6} n_c.
$$

Trong đó, `n_c` là số pixel thuộc lớp `c` trong mask chuẩn và `N` là tổng số pixel hợp lệ trên tập đánh giá. TP, FP và FN lần lượt là số pixel được dự đoán đúng vào lớp đang xét, gán nhầm vào lớp đó và bị bỏ sót. Nhãn 255 được bỏ qua. Các metric được tổng hợp trên toàn tập đánh giá, không lấy trung bình IoU từng ảnh. Loss được tính bằng Cross-Entropy trung bình trên các pixel hợp lệ.

Một cách trực giác, các tầng càng sâu thì thông tin ngữ nghĩa được mã hóa càng phong phú. Trong những lần thử ban đầu, chúng tôi sử dụng đầu ra của khối tích chập cuối trong backbone ResNet làm đầu vào cho head phân đoạn để dự đoán nhãn từng pixel, sau đó thử kết hợp thêm thông tin từ các tầng trước bằng FPN. Hai chế độ đóng băng backbone và fine-tune cả backbone cùng head được khảo sát. Dù kết quả được cải thiện qua các phiên bản, mask dự đoán vẫn còn bỏ sót một số vùng vật thể và nhầm lẫn giữa các lớp, đặc biệt là ghế và sofa. Khi mạng đi sâu hơn, độ phân giải không gian giảm, gây khó khăn cho việc khôi phục biên và chi tiết vật thể.

Vì vậy, chúng tôi tìm đến nhánh semantic segmentation của [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446). Kiến trúc này tận dụng đặc trưng ở nhiều mức của FPN, kết hợp thông tin ngữ nghĩa và thông tin không gian để tạo dự đoán lớp cho từng pixel.

<p align="center">
  <img src="./assets/semantic_segmentation.png" width="1000" alt="Ảnh chụp đường phố bên trái và mask semantic segmentation bên phải, các vùng cùng lớp có cùng màu" />
  <br>
  <em>Hình 2. Minh họa semantic segmentation: ảnh gốc bên trái và bản đồ nhãn lớp bên phải. Các vùng thuộc cùng một lớp, chẳng hạn các xe ô tô, được biểu diễn bằng cùng một màu.</em>
</p>

Nguồn hình 2: [IBM — What is image segmentation?](https://www.ibm.com/think/topics/image-segmentation).

## III. Feature Pyramid Network

Các đặc trưng ở tầng sâu giúp mạng nhận biết nội dung của ảnh, nhưng có độ phân giải thấp nên khó giữ lại vị trí và đường biên của vật thể. Ngược lại, các tầng trước còn nhiều chi tiết không gian nhưng thông tin ngữ nghĩa chưa phong phú. Feature Pyramid Network (FPN) kết hợp hai nguồn thông tin này để tạo ra các đặc trưng hữu ích ở nhiều mức độ phân giải.

Trong bài này, chúng tôi sử dụng ResNet50 kết hợp với nhánh phân đoạn ngữ nghĩa được trình bày trong [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446). Luồng xử lý gồm ba phần: trích xuất đặc trưng, xây dựng tháp đặc trưng và hợp nhất để dự đoán nhãn cho từng pixel.

**a) Bottom-up pathway**

Bottom-up pathway là đường truyền thuận qua backbone ResNet50. Khi ảnh đi qua các stage, kích thước bản đồ đặc trưng giảm dần, trong khi khả năng biểu diễn nội dung trở nên phong phú hơn. Thay vì chỉ sử dụng đầu ra cuối cùng, FPN lấy đặc trưng từ bốn stage, ký hiệu là **C2–C5**. Nhờ đó, mạng có thể khai thác cả thông tin không gian ở các tầng trước và thông tin ngữ nghĩa ở các tầng sâu.

```mermaid
block-beta
    columns 3
    Input["Input<br/>Ảnh BGR đã chuẩn hóa"] space space
    space:3
    Pad["Zero Padding<br/>3 pixel, tích hợp trong Conv 7×7"] space space
    space:3
    Stem["Stage 1 · Stem<br/>Conv 7×7 → FrozenBN<br/>ReLU → MaxPool 3×3"] space space
    space:3
    S2["Stage 2<br/>1 Conv Block + 2 ID Blocks"] space C2["C2<br/>stride = 4 · 256 kênh"]
    space:3
    S3["Stage 3<br/>1 Conv Block + 3 ID Blocks"] space C3["C3<br/>stride = 8 · 512 kênh"]
    space:3
    S4["Stage 4<br/>1 Conv Block + 5 ID Blocks"] space C4["C4<br/>stride = 16 · 1024 kênh"]
    space:3
    S5["Stage 5<br/>1 Conv Block + 2 ID Blocks"] space C5["C5<br/>stride = 32 · 2048 kênh"]

    Input --> Pad
    Pad --> Stem
    Stem --> S2
    S2 --> S3
    S3 --> S4
    S4 --> S5
    S2 --> C2
    S3 --> C3
    S4 --> C4
    S5 --> C5

    classDef backbone fill:#edf3ff,stroke:#8daee0,color:#182b49
    classDef features fill:#fff5ce,stroke:#c9a443,color:#45370e
    classDef padding fill:#f0e8fa,stroke:#9a7cb8,color:#423052
    class Input,Stem,S2,S3,S4,S5 backbone
    class Pad padding
    class C2,C3,C4,C5 features
```

*Sơ đồ 3. Các thành phần của từng stage trong ResNet50. Stride là tỷ lệ giảm kích thước tích lũy so với input; zero padding được vẽ riêng để dễ theo dõi nhưng nằm trong Conv 7×7.*

Conv Block và Identity Block (ID Block) đều có nhánh chính **Conv 1×1 → Conv 3×3 → Conv 1×1**, kết hợp với nhánh shortcut rồi qua ReLU. Conv Block dùng tích chập 1×1 ở shortcut để khớp kích thước hoặc số kênh, còn ID Block giữ nguyên shortcut. Các lớp chuẩn hóa trong backbone của bản 09 là FrozenBN.

**b) Top-down pathway và lateral connections**

Đường **top-down** bắt đầu từ đặc trưng sâu nhất và lần lượt tăng độ phân giải để truyền thông tin ngữ nghĩa về các mức phía trước. Tại mỗi mức, **lateral connection** đưa đặc trưng từ đường bottom-up qua một tích chập 1×1 để khớp số kênh, rồi cộng với đặc trưng từ trên xuống. Sự kết hợp này bổ sung thông tin không gian cho biểu diễn ngữ nghĩa ở tầng sâu.

Các đặc trưng hợp nhất được ký hiệu là **M**. Mỗi M tiếp tục truyền xuống mức tiếp theo, đồng thời đi qua tích chập 3×3 để tạo đầu ra **P**. Kết quả là tháp **P2–P5**, cùng có 256 kênh nhưng ở các độ phân giải khác nhau.

```mermaid
block-beta
    columns 5
    C5["C5<br/>2048 kênh"] space M5["M5<br/>256 kênh"] space P5["P5 · 1/32<br/>256 kênh"]
    space:5
    C4["C4<br/>1024 kênh"] space M4(("M4 +")) space P4["P4 · 1/16<br/>256 kênh"]
    space:5
    C3["C3<br/>512 kênh"] space M3(("M3 +")) space P3["P3 · 1/8<br/>256 kênh"]
    space:5
    C2["C2<br/>256 kênh"] space M2(("M2 +")) space P2["P2 · 1/4<br/>256 kênh"]

    C5 -- "Conv 1×1" --> M5
    M5 -- "Conv 3×3" --> P5
    M5 -- "Nearest ×2" --> M4
    C4 -- "Conv 1×1" --> M4
    M4 -- "Conv 3×3" --> P4
    M4 -- "Nearest ×2" --> M3
    C3 -- "Conv 1×1" --> M3
    M3 -- "Conv 3×3" --> P3
    M3 -- "Nearest ×2" --> M2
    C2 -- "Conv 1×1" --> M2
    M2 -- "Conv 3×3" --> P2

    classDef backbone fill:#edf3ff,stroke:#8daee0,color:#182b49
    classDef fusion fill:#fff5ce,stroke:#c9a443,color:#45370e
    classDef output fill:#ffe4e1,stroke:#c66d69,color:#4a2321
    class C5,C4,C3,C2 backbone
    class M5,M4,M3,M2 fusion
    class P5,P4,P3,P2 output
```

*Sơ đồ 4. Đi ngang là kết nối đặc trưng từ backbone và tạo đầu ra P; đi dọc là đường top-down. Dấu cộng biểu diễn phép cộng từng phần tử.*

## IV. Segmentation Head

Trong bài toán phân đoạn đồ vật, segmentation head nhận các đặc trưng P2–P5 từ FPN và tạo dự đoán cho từng pixel. Head kết hợp thông tin ở nhiều độ phân giải để xác định các vùng thuộc sáu lớp đồ vật và background, tạo thành mask phân đoạn bảy lớp.

<p align="center">
  <img src="./assets/semantic_head_paper.png" width="800" alt="Nhánh semantic của Panoptic FPN: bốn mức FPN qua convolution và tăng mẫu về 128 kênh ở tỷ lệ 1/4, cộng lại rồi dự đoán C lớp" />
  <br>
  <em>Tổng thể segmentation head: bốn mức FPN được đưa về cùng độ phân giải, hợp nhất rồi tạo dự đoán lớp cho từng pixel. Trong bài này, C = 7.</em>
</p>

Nguồn hình: Figure 3, [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446).

**a) Multi-scale feature processing**

Head nhận bốn bản đồ đặc trưng P2–P5 từ FPN và xử lý chúng qua bốn nhánh. Mỗi khối gồm **Conv 3×3 → GroupNorm → ReLU**: tích chập học đặc trưng phục vụ phân đoạn, GroupNorm chuẩn hóa đặc trưng, còn ReLU tạo phép biến đổi phi tuyến. Khối đầu của mỗi nhánh đưa số kênh từ 256 về 128.

Các nhánh dùng **nội suy bilinear** để tăng độ phân giải sau mỗi khối khi cần. P2 giữ nguyên kích thước; P3, P4 và P5 lần lượt cần một, hai và ba lần tăng mẫu ×2. Nhờ đó, cả bốn nhánh cùng đạt 128 kênh ở tỷ lệ 1/4 so với input.

**b) Feature aggregation**

Các đầu ra đã cùng kích thước được **cộng từng phần tử** thành một bản đồ đặc trưng chung. Bước này kết hợp thông tin từ các mức của FPN để phục vụ dự đoán trên toàn ảnh. Kết quả hợp nhất vẫn có 128 kênh ở tỷ lệ 1/4.

```mermaid
block-beta
    columns 4
    P2["P2 · 1/4<br/>256 kênh"] P3["P3 · 1/8<br/>256 kênh"] P4["P4 · 1/16<br/>256 kênh"] P5["P5 · 1/32<br/>256 kênh"]
    space:4
    B2["Conv 3×3: 256 → 128<br/>GroupNorm → ReLU<br/>Giữ độ phân giải"] B3["Conv 3×3: 256 → 128<br/>GroupNorm → ReLU<br/>Bilinear ×2"] B41["Conv 3×3: 256 → 128<br/>GroupNorm → ReLU<br/>Bilinear ×2"] B51["Conv 3×3: 256 → 128<br/>GroupNorm → ReLU<br/>Bilinear ×2"]
    space:4
    space:2 B42["Conv 3×3: 128 → 128<br/>GroupNorm → ReLU<br/>Bilinear ×2"] B52["Conv 3×3: 128 → 128<br/>GroupNorm → ReLU<br/>Bilinear ×2"]
    space:4
    space:3 B53["Conv 3×3: 128 → 128<br/>GroupNorm → ReLU<br/>Bilinear ×2"]
    space:4
    E2["128 kênh · 1/4"] E3["128 kênh · 1/4"] E4["128 kênh · 1/4"] E5["128 kênh · 1/4"]
    space:4
    Sum["Cộng từng phần tử từ bốn nhánh<br/>128 kênh · tỷ lệ 1/4"]:4

    P2 --> B2
    B2 --> E2
    P3 --> B3
    B3 --> E3
    P4 --> B41
    B41 --> B42
    B42 --> E4
    P5 --> B51
    B51 --> B52
    B52 --> B53
    B53 --> E5
    E2 --> Sum
    E3 --> Sum
    E4 --> Sum
    E5 --> Sum

    classDef pyramid fill:#edf3ff,stroke:#8daee0,color:#182b49
    classDef processing fill:#fff5ce,stroke:#c9a443,color:#45370e
    classDef aligned fill:#e7f5e8,stroke:#64a36d,color:#23452a
    class P2,P3,P4,P5 pyramid
    class B2,B3,B41,B42,B51,B52,B53 processing
    class E2,E3,E4,E5,Sum aligned
```

*Sơ đồ 5. Các khối tích chập và tăng mẫu đưa bốn mức FPN về cùng kích thước trước khi hợp nhất.*

**c) Pixel-wise prediction**

Đặc trưng hợp nhất được đưa qua **Conv 1×1** để tạo bảy bản đồ điểm, tương ứng với sáu lớp đồ vật và background. **Nội suy bilinear ×4** đưa các bản đồ này về độ phân giải ảnh đầu vào. Softmax biểu diễn điểm lớp thành xác suất tại mỗi pixel, từ đó chọn lớp có xác suất cao nhất để tạo mask nhãn 0–6.

Trong code, vùng padding được cắt bỏ trước khi lấy argmax trực tiếp trên logits; cách này cho cùng nhãn với softmax rồi argmax.

Mask đầu ra xác định vùng ảnh thuộc từng lớp đồ vật. Khi hiển thị, mỗi lớp được gán một màu và phủ lên ảnh gốc để quan sát vị trí, hình dạng và đường biên dự đoán. Các vật thể thuộc cùng một lớp mang cùng nhãn trong mask.

```mermaid
flowchart TB
    Fused["Đặc trưng hợp nhất<br/>128 kênh · tỷ lệ 1/4"]
    Fused --> Classifier["Conv 1×1: 128 → C<br/>C = 7 lớp"]
    Classifier --> Resize["Nội suy bilinear ×4<br/>Khôi phục kích thước input"]
    Resize --> Softmax["Softmax theo chiều lớp<br/>Xác suất lớp tại từng pixel"]
    Softmax -->|"Chọn lớp có xác suất cao nhất"| Mask["Mask nhãn<br/>Mỗi pixel mang nhãn 0–6"]
    Mask --> Display["Output<br/>Mask màu phủ lên ảnh gốc"]

    classDef features fill:#e7f5e8,stroke:#64a36d,color:#23452a
    classDef prediction fill:#ffe4e1,stroke:#c66d69,color:#4a2321
    classDef display fill:#f0e8fa,stroke:#9a7cb8,color:#423052
    class Fused features
    class Classifier,Resize,Softmax prediction
    class Mask features
    class Display display
```

*Sơ đồ 6. Tạo mask phân đoạn bảy lớp và hiển thị kết quả trên ảnh gốc.*

## V. Results

Chúng tôi so sánh hai chế độ **head-only** và **full fine-tuning**, sử dụng checkpoint có validation mIoU cao nhất của mỗi lượt. Chất lượng cuối cùng được đánh giá trên **30 ảnh test nội bộ**, bao gồm background và bỏ qua nhãn 255. Validation được dùng để chọn checkpoint; tập test được dùng để báo cáo kết quả cuối cùng.

**a) Quantitative results**

| Chế độ | Validation mIoU | Test mIoU | Test fwIoU | Test loss | Epoch checkpoint |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Head-only | **72,18%** | 60,31% | **77,46%** | 0,6755 | 29 |
| Full fine-tuning | 69,11% | **62,11%** | 76,57% | 0,7876 | 14 |



| Lớp | Test IoU — Head-only | Test IoU — Full fine-tuning |
| :--- | ---: | ---: |
| Background | **87,78%** | 86,74% |
| Bottle | 73,82% | **81,06%** |
| Chair | 12,89% | **27,26%** |
| Dining table | 52,97% | **55,64%** |
| Potted plant | 66,02% | **66,77%** |
| Sofa | **45,23%** | 29,71% |
| TV/Monitor | 83,43% | **87,59%** |



**b) Training curves**

<p align="center">
  <img src="./assets/results_ab_learning_curves.png" width="1100" alt="Đồ thị so sánh 09A và 09B: mIoU train và validation, validation loss và chênh lệch mIoU train-validation theo epoch" />
  <br>
  <em>Hình 3. Lịch sử huấn luyện của A và B. Trong biểu đồ mIoU, đường nét đứt là kết quả đánh giá trên tập train và đường liền là validation. Chênh lệch mIoU được biểu diễn bằng điểm phần trăm.</em>
</p>

**c) Segmentation results**

<p align="center">
  <img src="./assets/results_ab_test_segmentation.png" width="1100" alt="Bốn ảnh test được trình bày theo cột: ảnh gốc, mask chuẩn, dự đoán 09A head-only và dự đoán 09B full fine-tuning" />
  <br>
  <em>Hình 4. So sánh dự đoán trên bốn ảnh đầu tiên trong danh sách test cố định.</em>
</p>


**d) Comparison with the paper**

| Mô hình | Backbone | Dữ liệu đánh giá | Số lớp | mIoU |
| :--- | :--- | :--- | ---: | ---: |
| Bài báo — Semantic FPN | ResNet-101-FPN | Cityscapes validation | 19 | 77,7% |
| Bài báo — Semantic FPN | ResNeXt-101-FPN | Cityscapes validation | 19 | 79,1% |
| Bài này — Head-only | ResNet50-FPN | VOC subset, 30 ảnh test nội bộ | 7 | 60,31% |
| Bài này — Full fine-tuning | ResNet50-FPN | VOC subset, 30 ảnh test nội bộ | 7 | 62,11% |

Reference: [Panoptic Feature Pyramid Networks](https://arxiv.org/html/1901.02446v2#S4.SS2), Table 1(a).

## References

1. A. Kirillov, R. Girshick, K. He, and P. Dollár. [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446). CVPR, 2019.
2. T.-Y. Lin et al. [Feature Pyramid Networks for Object Detection](https://arxiv.org/abs/1612.03144). CVPR, 2017.
3. PASCAL VOC. [The PASCAL Visual Object Classes Challenge 2012 (VOC2012)](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/).
4. T.-Y. Lin et al. [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312). ECCV, 2014.
5. FAIR. [Detectron2 Model Zoo](https://github.com/facebookresearch/detectron2/blob/main/MODEL_ZOO.md). Nguồn checkpoint `panoptic_fpn_R_50_3x`.
6. K. He, X. Zhang, S. Ren, and J. Sun. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR, 2016.
7. J. Long, E. Shelhamer, and T. Darrell. [Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038). CVPR, 2015. Nguồn định nghĩa mIoU và fwIoU.

