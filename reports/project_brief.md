# PROJECT 17: PHÂN LOẠI HAI GIỐNG GẠO TỪ HÌNH DẠNG HẠT

## 1. Thông tin đề tài

- Học phần: Học máy cơ bản
- Chủ đề: Cây quyết định, cắt tỉa và rừng ngẫu nhiên
- Giảng viên: PGS.TS. Nguyễn Văn Hậu
- Lớp: 12424TN
- Sinh viên thực hiện: Nguyễn Thị Hồng Ngọc 
- Mã sinh viên: 12424024 
- Hình thức thực hiện: Cá nhân
- Thời gian thực hiện: 6 tuần

## 2. Bối cảnh thực tiễn

Một cơ sở đóng gói gạo có nhu cầu sàng lọc sơ bộ hai giống gạo Cammeo và Osmancik dựa trên các đặc trưng hình học được trích xuất từ ảnh hạt gạo.

Việc ứng dụng học máy có thể hỗ trợ quá trình phân loại, giảm thao tác thủ công và nâng cao tính nhất quán trong quá trình sàng lọc.

## 3. Câu hỏi nghiên cứu

Cây quyết định tối giản có đủ chính xác và dễ giải thích hay cần sử dụng mô hình rừng ngẫu nhiên?

## 4. Mục tiêu nghiên cứu

- Tìm hiểu và phân tích bộ dữ liệu Rice.
- Xây dựng các mô hình phân loại hai giống gạo.
- Khảo sát ảnh hưởng của độ sâu cây quyết định.
- Áp dụng kỹ thuật cắt tỉa cây bằng ccp_alpha.
- So sánh Decision Tree và Random Forest.
- Đánh giá hiệu năng và phân tích lỗi phân loại.
- Xây dựng ứng dụng web tích hợp mô hình học máy.

## 5. Đặc tả bài toán

- Loại bài toán: Phân loại nhị phân.
- Đơn vị quan sát: Một hạt gạo.
- Thời điểm dự đoán: Sau khi trích xuất các đặc trưng hình học từ ảnh.
- Đầu ra: Cammeo hoặc Osmancik, xác suất dự đoán và quy tắc cây.

### Đặc trưng đầu vào

1. Area
2. Perimeter
3. Major_Axis_Length
4. Minor_Axis_Length
5. Eccentricity
6. Convex_Area
7. Extent

Biến mục tiêu: Class.

## 6. Nguồn dữ liệu

- Dataset: Rice (Cammeo and Osmancik).
- Nguồn: UCI Machine Learning Repository.
- Số lượng mẫu: 3810.
- Số lượng đặc trưng: 7.
- Giấy phép: CC BY 4.0.
- DOI: https://doi.org/10.24432/C5MW4Z
- URL: https://archive.ics.uci.edu/dataset/545/rice%2Bcammeo%2Band%2Bosmancik

## 7. Phương pháp thực hiện

### 7.1. Mô hình cơ sở

- Majority Class.
- Decision Tree với max_depth = 1.

### 7.2. Mô hình chính

- Decision Tree có cắt tỉa.
- Random Forest.

### 7.3. Phân chia dữ liệu

- Training set: 70%.
- Validation set: 15%.
- Testing set: 15%.
- Random state: 42.
- Sử dụng phương pháp chia phân tầng.
- Các bản ghi trùng đặc trưng được giữ trong cùng một tập.

### 7.4. Phòng tránh Data Leakage

- Chia dữ liệu trước các bước tiền xử lý có học tham số.
- Chỉ sử dụng tập Train để khám phá dữ liệu phục vụ lựa chọn phương pháp.
- Lựa chọn tham số bằng Validation hoặc Cross Validation trên Train.
- Không sử dụng Test để lựa chọn mô hình hoặc tham số.
- Chỉ sử dụng Test cho đánh giá cuối cùng.

## 8. Thiết kế thí nghiệm

- Thí nghiệm 1: Khảo sát hiệu năng theo max_depth.
- Thí nghiệm 2: Cắt tỉa cây bằng ccp_alpha trên Cross Validation.
- Thí nghiệm 3: So sánh cây quyết định và rừng ngẫu nhiên về hiệu năng, thời gian và khả năng giải thích.
- Thí nghiệm 4: Phân tích vùng đặc trưng của các mẫu dự đoán sai.

## 9. Chỉ số đánh giá

- Accuracy.
- F1-macro.
- ROC-AUC.
- Confusion Matrix.

Sử dụng F1-macro trên tập Validation làm tiêu chí chính để lựa chọn mô hình. Sử dụng ngưỡng phân loại mặc định 0,5.

## 10. Công nghệ sử dụng

- Ngôn ngữ: Python.
- Xử lý dữ liệu: Pandas, NumPy, SciPy.
- Học máy: Scikit-learn.
- Trực quan hóa: Matplotlib, Seaborn.
- Backend: Flask.
- Frontend: HTML, CSS, JavaScript.
- Quản lý mã nguồn: Git và GitHub.
- Môi trường phát triển: Visual Studio Code.

## 11. Sản phẩm dự kiến

- Bộ mã nguồn có khả năng tái lập.
- Mô hình học máy đã huấn luyện.
- Báo cáo kết quả thực nghiệm.
- Website phân loại hạt gạo.
- API POST /api/rice-classify.
- Dashboard đánh giá mô hình.
- Model Card và Data Card.
- Báo cáo tổng kết và slide trình bày.

## 12. Giới hạn đề tài

Hệ thống chỉ hỗ trợ phân loại sơ bộ hai giống gạo Cammeo và Osmancik dựa trên các đặc trưng hình học.

Hệ thống không thay thế phương pháp kiểm nghiệm giống và chất lượng gạo chính thức. Dữ liệu đầu vào cần được trích xuất theo quy trình tương thích với dữ liệu huấn luyện.