# DATA CARD - RICE DATASET

## 1. Tổng quan

Bộ dữ liệu Rice (Cammeo and Osmancik) được
cung cấp bởi UCI Machine Learning Repository.

Bộ dữ liệu gồm 3810 mẫu hạt gạo thuộc hai
giống Cammeo và Osmancik, với 7 đặc trưng
hình học được trích xuất từ ảnh hạt gạo.

## 2. Nguồn gốc và giấy phép

- Nguồn: UCI Machine Learning Repository.
- DOI: https://doi.org/10.24432/C5MW4Z
- Giấy phép: CC BY 4.0.
- Ngày thu thập: 26/12/2026.

## 3. Cấu trúc dữ liệu

- Đơn vị quan sát: Một hạt gạo.
- Số mẫu: 3810.
- Số đặc trưng đầu vào: 7.
- Số biến mục tiêu: 1.
- Số lớp: 2.

## 4. Phân bố nhãn

- Cammeo: 1630 mẫu (42.78%).
- Osmancik: 2180 mẫu (57.22%).

Dữ liệu có sự chênh lệch về số lượng mẫu
giữa hai lớp. Phương pháp chia phân tầng
được đề xuất nhằm duy trì tỷ lệ các lớp.

## 5. Chất lượng dữ liệu

- Kiểm tra cấu trúc dữ liệu: Đã thực hiện.
- Kiểm tra số lượng mẫu: Đã thực hiện.
- Kiểm tra nhãn: Đã xác nhận hai lớp.
- Kiểm tra giá trị thiếu: Chưa thực hiện.
- Kiểm tra bản ghi trùng lặp: Chưa thực hiện.
- Kiểm tra giá trị bất thường: Chưa thực hiện.

Các kết quả kiểm tra còn lại sẽ được cập nhật
sau bước kiểm tra và tiền xử lý dữ liệu.

## 6. Phương án phân chia dữ liệu

- Train: 70%.
- Validation: 15%.
- Test: 15%.
- Random seed: 42.

Các bản ghi có cùng đặc trưng được giữ
trong cùng một tập để hạn chế Data Leakage.

## 7. Mục đích sử dụng

Xây dựng và đánh giá mô hình học máy
phân loại hai giống gạo Cammeo và Osmancik.

## 8. Hạn chế

- Chỉ bao gồm hai giống gạo.
- Không cung cấp ảnh gốc cho từng mẫu
  trong tệp dữ liệu đang sử dụng.
- Khả năng dự đoán phụ thuộc vào chất lượng
  và tính nhất quán của đặc trưng đầu vào.
- Chưa đánh giá khả năng tổng quát hóa
  trên dữ liệu từ nguồn độc lập.

## 9. Đạo đức và sử dụng có trách nhiệm

Hệ thống chỉ hỗ trợ sàng lọc sơ bộ,
không thay thế quy trình kiểm nghiệm
giống gạo chính thức.

## 10. Khả năng tái lập

Dữ liệu được tải và chuyển đổi tự động
bằng chương trình src/data.py.

Thông tin nguồn và mã SHA256 được lưu
trong data/README.md.