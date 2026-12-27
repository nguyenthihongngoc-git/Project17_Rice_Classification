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

## Random Forest Experiment – Project 17

### Công việc đã thực hiện

- Xây dựng chương trình thực nghiệm Random Forest.
- Khảo sát 24 cấu hình với các tham số n_estimators, max_depth và max_features.
- Huấn luyện và đánh giá mô hình trên tập Train và Validation.
- Lựa chọn cấu hình tốt nhất dựa trên F1-macro.
- Phân tích Confusion Matrix.
- Đánh giá Feature Importance và Permutation Importance.
- So sánh Random Forest với ba mô hình Decision Tree.
- Phân tích Overfitting và Generalization Gap.
- Tạo 9 biểu đồ trực quan hóa kết quả.
- Lưu mô hình và hoàn thiện báo cáo thực nghiệm.

### Kết quả đạt được

- Best Configuration: ID 15.
- n_estimators: 100.
- max_depth: None.
- max_features: sqrt.
- Train Accuracy: 100%.
- Validation Accuracy: 92.64%.
- Validation F1-macro: 92.42%.
- Validation ROC-AUC: 96.94%.
- Generalization Gap: 7.36 điểm phần trăm.

### Sản phẩm hoàn thành

- src/random_forest_experiment.py
- models/random_forest_best.joblib
- reports/random_forest_report.md
- 6 file kết quả CSV/JSON trong reports/results.
- 9 biểu đồ trong reports/figures.

### Trạng thái

Completed.

### Công việc tiếp theo

- Tiếp tục đánh giá và lựa chọn mô hình.
- Giữ riêng tập Test trong quá trình lựa chọn.
- Thực hiện đánh giá cuối cùng trên tập Test.
- Xây dựng API và giao diện ứng dụng.

## So sánh mô hình, tối ưu tham số và phân tích lỗi phân loại

### 1. Công việc đã thực hiện

- Thực hiện cắt tỉa cây quyết định bằng phương pháp Cost Complexity Pruning kết hợp Stratified 5-Fold Cross-Validation.
- So sánh hai giá trị ccp_alpha có kết quả Cross-Validation tốt nhất.
- So sánh các mô hình Decision Tree và Random Forest dựa trên kết quả Validation và Cross-Validation.
- Tối ưu tham số Random Forest bằng GridSearchCV với 18 cấu hình khác nhau.
- Phát hiện và khắc phục lỗi sử dụng nhầm cột group_id trong quá trình huấn luyện và Cross-Validation.
- Thực hiện lại các thực nghiệm bị ảnh hưởng với đúng 7 đặc trưng hình thái của hạt gạo.
- Kiểm tra và xác nhận cả 7 mô hình đã lưu đều sử dụng đúng các đặc trưng đầu vào.
- Đánh giá mô hình Random Forest Tuned trên tập Validation.
- Phân tích các mẫu bị phân loại sai của 6 mô hình học máy.
- Xây dựng ma trận lỗi chung, biểu đồ phân tán, biểu đồ hộp và thống kê xác suất dự đoán.
- Hoàn thiện báo cáo phân tích lỗi `error_analysis_report.md`.

### 2. Kết quả đạt được

Cấu hình Random Forest tối ưu:

| Tham số | Giá trị |
|---|---|
| n_estimators | 100 |
| max_depth | 5 |
| min_samples_leaf | 1 |
| max_features | sqrt |
| random_state | 42 |

Kết quả đánh giá Random Forest Tuned:

| Chỉ số | Kết quả |
|---|---:|
| CV F1-macro | 92,45% |
| Validation Accuracy | 91,94% |
| Validation Precision-macro | 92,06% |
| Validation Recall-macro | 91,46% |
| Validation F1-macro | 91,71% |
| Validation ROC-AUC | 97,04% |
| Generalization Gap (Accuracy) | 2,21% |
| Kích thước mô hình | 639,93 KiB |

Kết quả kiểm tra và phân tích lỗi:

- Cả 7 mô hình đã lưu đều đạt yêu cầu kiểm tra đặc trưng đầu vào.
- Random Forest Tuned giảm khoảng 81,43% kích thước so với Random Forest Original.
- Có 518/571 mẫu được cả 6 mô hình dự đoán đúng.
- Có 53 mẫu bị ít nhất một mô hình phân loại sai.
- Có 37 mẫu bị cả 6 mô hình phân loại sai.
- Các mẫu dự đoán sai thường xuất hiện trong vùng có đặc trưng hình thái tương đồng giữa hai giống gạo.

### 3. Nhận xét

Việc tối ưu tham số Random Forest giúp giảm đáng kể độ phức tạp của mô hình và khoảng cách giữa kết quả huấn luyện và đánh giá.

Mặc dù Random Forest Original đạt F1-macro cao hơn trên tập Validation, Random Forest Tuned có kết quả Cross-Validation tốt hơn, kích thước nhỏ hơn và ROC-AUC cao hơn trên Validation.

Kết quả phân tích lỗi cho thấy những mẫu Cammeo có kích thước nhỏ và những mẫu Osmancik có kích thước lớn so với nhóm dự đoán đúng thường dễ bị phân loại nhầm.

Random Forest Tuned được đề xuất làm mô hình triển khai cuối cùng dựa trên sự cân bằng giữa hiệu suất phân loại, khả năng tổng quát hóa và độ phức tạp của mô hình.

### 4. Công việc tiếp theo

- Xác nhận và hoàn thiện báo cáo lựa chọn mô hình cuối cùng.
- Đánh giá mô hình đã lựa chọn trên tập Test.
- Tổng hợp các chỉ số và biểu đồ đánh giá cuối cùng.
- Hoàn thiện Model Card.
- Xây dựng API dự đoán bằng Flask.
- Xây dựng giao diện website phân loại gạo.
- Kiểm thử chức năng và hệ thống.
- Hoàn thiện báo cáo đồ án và slide thuyết trình.

### 5. Ghi chú

Tập Test chưa được sử dụng trong quá trình huấn luyện, tối ưu tham số, so sánh mô hình và phân tích lỗi. Tập Test chỉ được sử dụng để đánh giá cuối cùng sau khi đã xác nhận và cố định mô hình.

## Lựa chọn mô hình cuối cùng

### Công việc đã thực hiện

- Tổng hợp kết quả Validation và Cross-Validation của sáu mô hình.
- So sánh hiệu suất, thời gian huấn luyện, độ phức tạp và khả năng giải thích.
- Sử dụng kết quả Error Analysis để đánh giá hạn chế của các mô hình.
- Lựa chọn Random Forest Tuned làm mô hình triển khai cuối cùng.
- Giữ Decision Tree Pruned CV làm mô hình đối chứng.
- Hoàn thiện báo cáo `model_selection_report.md`.

### Kết quả

- Mô hình được lựa chọn: Random Forest Tuned.
- File mô hình: `models/random_forest_tuned.joblib`.
- Validation Accuracy: 91.94%.
- Validation F1-macro: 91.71%.
- Validation ROC-AUC: 97.04%.
- CV F1-macro: 92.45%.

### Công việc tiếp theo

- Cố định mô hình và cấu hình đã lựa chọn.
- Đánh giá mô hình trên tập Test độc lập.
- Hoàn thiện Model Card.
- Xây dựng API và giao diện ứng dụng Flask.