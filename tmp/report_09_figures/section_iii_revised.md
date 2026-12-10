## III. Feature Pyramid Network

Các đặc trưng ở tầng sâu giúp mạng nhận biết nội dung của ảnh, nhưng có độ phân giải thấp nên khó giữ lại vị trí và đường biên của vật thể. Ngược lại, các tầng trước còn nhiều chi tiết không gian nhưng thông tin ngữ nghĩa chưa phong phú. Feature Pyramid Network (FPN) kết hợp hai nguồn thông tin này để tạo ra các đặc trưng hữu ích ở nhiều mức độ phân giải.

Trong bài này, chúng tôi sử dụng ResNet50 kết hợp với nhánh phân đoạn ngữ nghĩa được trình bày trong [Panoptic Feature Pyramid Networks](https://arxiv.org/abs/1901.02446). Luồng xử lý gồm ba phần: trích xuất đặc trưng, xây dựng tháp đặc trưng và hợp nhất để dự đoán nhãn cho từng pixel.

**a) Bottom-up pathway**

Bottom-up pathway là đường truyền thuận qua backbone ResNet50. Khi ảnh đi qua các stage, kích thước bản đồ đặc trưng giảm dần, trong khi khả năng biểu diễn nội dung trở nên phong phú hơn. Thay vì chỉ sử dụng đầu ra cuối cùng, FPN lấy đặc trưng từ bốn stage, ký hiệu là **C2–C5**. Nhờ đó, mạng có thể khai thác cả thông tin không gian ở các tầng trước và thông tin ngữ nghĩa ở các tầng sâu.

```mermaid
block-beta
    columns 3
    Input["Ảnh đầu vào"] space space
    space:3
    Stem["Stem<br/>Tích chập và pooling"] space space
    space:3
    S2["Stage 2"] space C2["C2 · tỷ lệ 1/4"]
    space:3
    S3["Stage 3"] space C3["C3 · tỷ lệ 1/8"]
    space:3
    S4["Stage 4"] space C4["C4 · tỷ lệ 1/16"]
    space:3
    S5["Stage 5"] space C5["C5 · tỷ lệ 1/32"]

    Input --> Stem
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
    class Input,Stem,S2,S3,S4,S5 backbone
    class C2,C3,C4,C5 features
```

*Sơ đồ 3. ResNet50 trích xuất C2–C5 cho FPN. Đi xuống các stage, độ phân giải giảm dần và đặc trưng mang thông tin ngữ nghĩa phong phú hơn.*

**b) Top-down pathway và lateral connections**

Đường **top-down** bắt đầu từ đặc trưng sâu nhất và lần lượt tăng độ phân giải để truyền thông tin ngữ nghĩa về các mức phía trước. Tại mỗi mức, **lateral connection** đưa đặc trưng từ đường bottom-up qua một tích chập 1×1 để khớp số kênh, rồi cộng với đặc trưng từ trên xuống. Sự kết hợp này bổ sung thông tin không gian cho biểu diễn ngữ nghĩa ở tầng sâu.

Các đặc trưng hợp nhất được ký hiệu là **M**. Mỗi M tiếp tục truyền xuống mức tiếp theo, đồng thời đi qua tích chập 3×3 để tạo đầu ra **P**. Kết quả là tháp **P2–P5**, cùng có 256 kênh nhưng ở các độ phân giải khác nhau.

```mermaid
block-beta
    columns 5
    C5["C5"] space M5["M5"] space P5["P5 · 1/32"]
    space:5
    C4["C4"] space M4(("+<br/>M4")) space P4["P4 · 1/16"]
    space:5
    C3["C3"] space M3(("+<br/>M3")) space P3["P3 · 1/8"]
    space:5
    C2["C2"] space M2(("+<br/>M2")) space P2["P2 · 1/4"]

    C5 -- "Conv 1×1" --> M5
    M5 -- "Conv 3×3" --> P5
    M5 -- "Tăng mẫu ×2" --> M4
    C4 -- "Conv 1×1" --> M4
    M4 -- "Conv 3×3" --> P4
    M4 -- "Tăng mẫu ×2" --> M3
    C3 -- "Conv 1×1" --> M3
    M3 -- "Conv 3×3" --> P3
    M3 -- "Tăng mẫu ×2" --> M2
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

**c) Semantic segmentation branch**

Nhánh semantic sử dụng cả bốn mức của FPN để tạo dự đoán dày đặc trên ảnh. Mỗi mức được xử lý bằng các khối tích chập và đưa về cùng độ phân giải. Đặc trưng càng nhỏ cần càng nhiều bước tăng mẫu; vì vậy P5 đi qua nhiều bước hơn P2. Khi cùng đạt 128 kênh ở tỷ lệ 1/4, các nhánh được cộng lại để kết hợp thông tin ở nhiều mức.

```mermaid
block-beta
    columns 4
    P2["P2 · 1/4"] P3["P3 · 1/8"] P4["P4 · 1/16"] P5["P5 · 1/32"]
    space:4
    B2["Conv<br/>Giữ độ phân giải"] B3["Conv → tăng mẫu ×2"] B41["Conv → tăng mẫu ×2"] B51["Conv → tăng mẫu ×2"]
    space:4
    space:2 B42["Conv → tăng mẫu ×2"] B52["Conv → tăng mẫu ×2"]
    space:4
    space:3 B53["Conv → tăng mẫu ×2"]
    space:4
    E2["128 kênh · 1/4"] E3["128 kênh · 1/4"] E4["128 kênh · 1/4"] E5["128 kênh · 1/4"]
    space:4
    Sum["Cộng đặc trưng từ bốn nhánh"]:4
    space:4
    space Classifier["Conv 1×1<br/>Bản đồ điểm của 7 lớp"]:2 space
    space:4
    space Resize["Khôi phục kích thước ảnh"]:2 space
    space:4
    space Mask["Chọn lớp cho từng pixel<br/>Mask semantic segmentation"]:2 space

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
    Sum --> Classifier
    Classifier --> Resize
    Resize --> Mask

    classDef pyramid fill:#edf3ff,stroke:#8daee0,color:#182b49
    classDef processing fill:#fff5ce,stroke:#c9a443,color:#45370e
    classDef aligned fill:#e7f5e8,stroke:#64a36d,color:#23452a
    classDef output fill:#ffe4e1,stroke:#c66d69,color:#4a2321
    class P2,P3,P4,P5 pyramid
    class B2,B3,B41,B42,B51,B52,B53 processing
    class E2,E3,E4,E5,Sum aligned
    class Classifier,Resize,Mask output
```

*Sơ đồ 5. Bốn nhánh đưa đặc trưng về cùng độ phân giải, hợp nhất rồi tạo mask. Mỗi ô Conv gồm tích chập 3×3, GroupNorm và ReLU; tăng mẫu trong nhánh semantic dùng nội suy bilinear.*

Từ đặc trưng đã hợp nhất, tích chập 1×1 tạo bản đồ điểm cho từng lớp. Các bản đồ này được nội suy về kích thước ảnh và bỏ phần padding trước khi chọn lớp có điểm cao nhất tại mỗi pixel. Với bài toán đang xét, mask đầu ra gồm sáu lớp đồ vật và background; các vật thể thuộc cùng một lớp mang cùng nhãn, không phân biệt từng cá thể.
