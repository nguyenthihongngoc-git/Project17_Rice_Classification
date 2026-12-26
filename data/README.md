# Rice Dataset - Project 17

## 1. Thông tin bộ dữ liệu

- Tên: Rice (Cammeo and Osmancik)
- Nguồn: UCI Machine Learning Repository
- DOI: https://doi.org/10.24432/C5MW4Z
- URL: https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik
- Giấy phép: CC BY 4.0
- Ngày thu thập và xử lý: 26/12/2026
- Số lượng mẫu: 3810
- Số đặc trưng đầu vào: 7
- Biến mục tiêu: Class
- Loại bài toán: Binary Classification

## 2. Phân bố dữ liệu

| Giống gạo | Số lượng | Tỷ lệ |
|---|---:|---:|
| Cammeo | 1630 | 42.78% |
| Osmancik | 2180 | 57.22% |
| Tổng cộng | 3810 | 100% |

## 3. Các tệp dữ liệu

- rice.zip: Tệp dữ liệu tải từ UCI.
- Rice_Cammeo_Osmancik.arff: Tệp dữ liệu gốc.
- rice.csv: Tệp dữ liệu chuyển đổi sang định dạng CSV.

## 4. Kiểm tra tính toàn vẹn

Thuật toán: SHA256

Checksum của tệp ZIP:

fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9

## 5. Hướng dẫn tái tạo dữ liệu

Tại thư mục gốc của Project, chạy lệnh:

python src/data.py

Chương trình thực hiện:

1. Tải dữ liệu từ UCI.
2. Tính mã SHA256.
3. Giải nén tệp ZIP.
4. Đọc dữ liệu ARFF.
5. Chuyển đổi nhãn sang chuỗi.
6. Lưu dữ liệu dưới định dạng CSV.

## 6. Phạm vi sử dụng

Bộ dữ liệu được sử dụng để xây dựng và đánh giá
các mô hình phân loại hai giống gạo Cammeo
và Osmancik dựa trên đặc trưng hình học.

Không sử dụng kết quả để khẳng định khả năng
phân loại các giống gạo khác ngoài bộ dữ liệu.