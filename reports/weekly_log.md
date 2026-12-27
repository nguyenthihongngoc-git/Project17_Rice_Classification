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

## Giai đoạn phân tích khám phá dữ liệu (EDA)

Ngày thực hiện: 27/12/2026.

### Công việc đã thực hiện

- Thiết lập môi trường Jupyter Notebook.
- Xây dựng Notebook 01_EDA.ipynb.
- Phân tích thống kê mô tả dữ liệu.
- Phân tích phân bố hai lớp.
- Phân tích Histogram của 7 đặc trưng.
- So sánh hai giống gạo bằng Boxplot.
- Xây dựng ma trận tương quan Pearson.
- Phân tích Scatter Plot.
- So sánh giá trị trung bình theo từng lớp.
- Viết nhận xét và kết luận EDA.
- Lưu biểu đồ và bảng kết quả phân tích.

### Kết quả đạt được

- Hoàn thành phân tích trên 2667 mẫu Train.
- Tạo 5 file hình ảnh phục vụ báo cáo.
- Tạo 5 file CSV thống kê EDA.
- Xác định sự khác biệt về kích thước và
  hình dạng giữa hai giống gạo.
- Xác định các đặc trưng có tiềm năng
  phân loại tốt.
- Phát hiện các cặp đặc trưng có tương
  quan tuyến tính mạnh.
- Hoàn thiện phương án tiền xử lý dữ liệu.

### Công việc tiếp theo

- Xây dựng Majority Class Baseline.
- Huấn luyện Decision Tree cơ sở.
- Đánh giá mô hình trên tập Validation.
- Khảo sát ảnh hưởng của max_depth.
- Thực hiện Cost Complexity Pruning.
- Xây dựng mô hình Random Forest.

## Giai đoạn xây dựng mô hình Baseline

Ngày thực hiện: 27/12/2026.

### Công việc đã thực hiện

- Xây dựng chương trình src/train.py.
- Huấn luyện mô hình Majority Class.
- Huấn luyện Decision Tree với max_depth = 1.
- Đánh giá mô hình trên Train và Validation.
- Tính Accuracy, Precision-macro,
  Recall-macro, F1-macro và ROC-AUC.
- Xây dựng ma trận nhầm lẫn.
- Trực quan hóa cấu trúc cây quyết định.
- So sánh kết quả hai mô hình.
- Lưu mô hình dưới định dạng joblib.
- Hoàn thiện báo cáo Baseline.

### Kết quả đạt được

- Majority Class đạt Accuracy 57.27%
  trên tập Validation.
- Decision Tree Depth 1 đạt Accuracy
  91.77% và F1-macro 91.56%.
- Đặc trưng được lựa chọn tại nút gốc:
  Major_Axis_Length.
- Ngưỡng phân chia: 192.169128.
- Tạo 2 file mô hình, 4 biểu đồ và
  1 bảng kết quả thực nghiệm.
- Chưa sử dụng tập Test.

### Công việc tiếp theo

- Khảo sát ảnh hưởng của max_depth.
- Phân tích Underfitting và Overfitting.
- Xây dựng đường cong độ phức tạp mô hình.
- Thực hiện Cost Complexity Pruning.
- Lựa chọn cấu hình Decision Tree phù hợp.

## Giai đoạn khảo sát độ sâu Decision Tree

Ngày thực hiện: 27/12/2026.

### Công việc đã thực hiện

- Xây dựng chương trình depth_experiment.py.
- Khảo sát 13 cấu hình max_depth.
- Huấn luyện và đánh giá trên Train
  và Validation.
- So sánh Accuracy, Precision-macro,
  Recall-macro, F1-macro và ROC-AUC.
- Phân tích độ phức tạp của mô hình.
- Phân tích Underfitting và Overfitting.
- Vẽ biểu đồ Train và Validation.
- Lựa chọn cấu hình có F1-macro cao nhất.
- Lưu mô hình và kết quả thực nghiệm.
- Hoàn thiện báo cáo khảo sát độ sâu.

### Kết quả đạt được

- Hoàn thành 13 cấu hình thực nghiệm.
- Max depth được lựa chọn: 3.
- Số nút lá: 8.
- Train Accuracy: 93.33%.
- Validation Accuracy: 91.77%.
- Validation F1-macro: 91.57%.
- Validation ROC-AUC: 96.64%.
- Accuracy Gap: 1.56 điểm phần trăm.
- Phát hiện hiện tượng Overfitting rõ
  khi không giới hạn độ sâu.
- Tạo 1 file mô hình, 6 biểu đồ,
  1 file CSV và 1 file JSON.
- Chưa sử dụng tập Test.

### Công việc tiếp theo

- Nghiên cứu Cost Complexity Pruning.
- Khảo sát tham số ccp_alpha.
- So sánh cây trước và sau cắt tỉa.
- Lựa chọn cấu hình cây cắt tỉa phù hợp.
- Tiếp tục xây dựng Random Forest.

## Cost Complexity Pruning - Decision Tree

### Công việc đã thực hiện

- Xây dựng chương trình khảo sát Cost Complexity Pruning.
- Xác định 75 giá trị ccp_alpha từ tập Train.
- Huấn luyện và đánh giá các cấu hình trên tập Validation.
- Phân tích Accuracy, F1-macro và ROC-AUC.
- Phân tích độ sâu, số nút lá và Generalization Gap.
- Lựa chọn cấu hình cắt tỉa phù hợp.
- So sánh với Decision Tree Depth 1 và Best Depth.
- Trực quan hóa kết quả bằng 8 biểu đồ.
- Lưu mô hình và hoàn thiện báo cáo thực nghiệm.

### Kết quả đạt được

- Best CCP Alpha: 0.0014934657936732341.
- Actual Depth: 3.
- Number of Leaves: 6.
- Number of Nodes: 11.
- Train Accuracy: 93.33%.
- Validation Accuracy: 91.77%.
- Validation F1-macro: 91.57%.
- Validation ROC-AUC: 96.11%.
- Generalization Gap: 1.56 điểm phần trăm.
- Giảm 96.94% số nút lá so với cây không cắt tỉa.

### Sản phẩm hoàn thành

- src/pruning_experiment.py
- models/decision_tree_pruned.joblib
- reports/pruning_report.md
- reports/results/pruning_path.csv
- reports/results/pruning_experiment.csv
- reports/results/best_pruning_summary.json
- reports/results/pruning_model_comparison.csv
- 8 biểu đồ trong reports/figures.

### Trạng thái

Completed.

### Công việc tiếp theo

- Tiếp tục thực nghiệm các mô hình theo yêu cầu đề bài.
- So sánh hiệu quả và độ phức tạp của các mô hình.
- Lựa chọn mô hình cuối cùng dựa trên tập Validation.
- Tiếp tục giữ riêng tập Test.
