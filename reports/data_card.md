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

Kết quả kiểm tra bộ dữ liệu:

- Tổng số mẫu: 3810.
- Số đặc trưng đầu vào: 7.
- Số biến mục tiêu: 1.
- Kiểm tra cấu trúc dữ liệu: PASSED.
- Giá trị thiếu: 0.
- Bản ghi trùng lặp: 0.
- Bản ghi trùng đặc trưng: 0.
- Xung đột nhãn: 0.
- Giá trị không hợp lệ: 0.
- Giá trị không hữu hạn: 0.

### 5.1. Kiểm tra giá trị ngoại lệ

Phương pháp sử dụng: IQR với hệ số 1.5.
Việc kiểm tra được thực hiện trên tập Train.

| Đặc trưng | Số giá trị ngoại lệ |
|---|---:|
| Area | 2 |
| Perimeter | 0 |
| Major_Axis_Length | 0 |
| Minor_Axis_Length | 48 |
| Eccentricity | 11 |
| Convex_Area | 1 |
| Extent | 0 |

Đặc trưng Minor_Axis_Length có số lượng
giá trị ngoại lệ cao nhất, chiếm khoảng
1.80% số mẫu trong tập Train.

Các giá trị ngoại lệ được giữ nguyên vì
chưa có bằng chứng cho thấy đây là dữ liệu
sai hoặc lỗi trong quá trình thu thập.

Không thực hiện chuẩn hóa dữ liệu do các
mô hình Decision Tree và Random Forest
không yêu cầu bước này.

## 6. Phân chia dữ liệu

- Phương pháp: Stratified Split.
- Random seed: 42.
- Tỷ lệ phân chia: 70/15/15.

### 6.1. Kết quả phân chia

| Tập dữ liệu | Số mẫu | Tỷ lệ | Cammeo | Osmancik |
|---|---:|---:|---:|---:|
| Train | 2667 | 70.00% | 1141 | 1526 |
| Validation | 571 | 14.99% | 244 | 327 |
| Test | 572 | 15.01% | 245 | 327 |
| Tổng | 3810 | 100% | 1630 | 2180 |

### 6.2. Kiểm tra Data Leakage

- Train và Validation: PASSED.
- Train và Test: PASSED.
- Validation và Test: PASSED.
- Kiểm tra tổng số mẫu: PASSED.

Không phát hiện các bản ghi có cùng
đặc trưng xuất hiện giữa các tập dữ liệu.

Tập Train được sử dụng để phân tích
khám phá dữ liệu và huấn luyện mô hình.

Tập Validation được sử dụng để lựa chọn
mô hình và điều chỉnh siêu tham số.

Tập Test chỉ được sử dụng để đánh giá
mô hình cuối cùng.

### 6.3. Tệp dữ liệu đầu ra

- data/processed/train.csv
- data/processed/validation.csv
- data/processed/test.csv

### 6.4. Tệp báo cáo kiểm tra

- reports/results/data_quality.json
- reports/results/outlier_report.csv
- reports/results/split_summary.csv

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