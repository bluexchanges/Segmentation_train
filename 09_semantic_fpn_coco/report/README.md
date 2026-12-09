# Khảo sát chuyển giao đặc trưng ResNet50 cho phân đoạn ngữ nghĩa đồ vật

## I. Introduction

Mạng nơ-ron tích chập (CNN) trích xuất đặc trưng từ ảnh qua nhiều tầng, tạo ra các bản đồ đặc trưng có độ phân giải và mức độ ngữ nghĩa khác nhau. Vậy có thể tận dụng các đặc trưng đã học bằng cách chỉ thay head đầu ra cho một nhiệm vụ mới hay không?

Trong bài tập này, chúng tôi sử dụng một mạng ResNet pretrained để phân đoạn đồ vật trong ảnh, đồng thời so sánh hai chế độ: chỉ huấn luyện head khi đóng băng backbone và fine-tune toàn bộ mạng.

