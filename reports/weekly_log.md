# NHẬT KÝ THỰC HIỆN PROJECT 17

Hình thức thực hiện: Cá nhân

## Tuần 1: Chuẩn bị và thu thập dữ liệu

### Công việc đã thực hiện

- Cài đặt Python, Visual Studio Code và Git.
- Khởi tạo môi trường ảo Python.
- Cài đặt các thư viện cần thiết.
- Xây dựng cấu trúc thư mục Project.
- Khởi tạo Git repository.
- Đưa mã nguồn lên GitHub.
- Xác định bài toán và mục tiêu nghiên cứu.
- Xây dựng chương trình tải dữ liệu từ UCI.
- Chuyển đổi dữ liệu ARFF sang CSV.
- Xây dựng Data Dictionary và Data Card.

### Kết quả đạt được

- Môi trường lập trình hoạt động bình thường.
- Tải thành công 3810 mẫu dữ liệu.
- Xác nhận 7 đặc trưng và 2 lớp phân loại.
- Lưu dữ liệu tại data/raw/rice.csv.

### Khó khăn gặp phải

Quá trình cài đặt thư viện Python gặp lỗi
kết nối mạng và gián đoạn tải matplotlib.

### Biện pháp khắc phục

Thực hiện lại quá trình cài đặt và kiểm tra
khả năng import các thư viện cần thiết.

### Công việc tiếp theo

- Kiểm tra chất lượng dữ liệu.
- Kiểm tra giá trị thiếu và trùng lặp.
- Phân chia Train, Validation và Test.
- Phân tích khám phá dữ liệu EDA.

## Giai đoạn kiểm tra và tiền xử lý dữ liệu

### Công việc đã thực hiện

- Kiểm tra cấu trúc và kiểu dữ liệu.
- Kiểm tra giá trị thiếu.
- Kiểm tra bản ghi trùng lặp.
- Kiểm tra xung đột nhãn.
- Kiểm tra giá trị không hợp lệ.
- Phân chia dữ liệu bằng Stratified Split.
- Kiểm tra trùng đặc trưng giữa các tập.
- Phát hiện ngoại lệ bằng phương pháp IQR.
- Cập nhật Data Card.
- Lưu báo cáo chất lượng dữ liệu.

### Kết quả đạt được

- Không phát hiện giá trị thiếu.
- Không phát hiện bản ghi trùng lặp.
- Không phát hiện xung đột nhãn.
- Không phát hiện giá trị không hợp lệ.
- Train: 2667 mẫu.
- Validation: 571 mẫu.
- Test: 572 mẫu.
- Kiểm tra trùng đặc trưng giữa các tập:
  tất cả đều PASSED.
- Giữ nguyên các giá trị ngoại lệ.

### Công việc tiếp theo

- Phân tích khám phá dữ liệu (EDA).
- Phân tích phân bố các đặc trưng.
- Phân tích tương quan giữa các biến.
- Khảo sát sự khác biệt giữa hai giống gạo.
- Xây dựng mô hình Baseline.