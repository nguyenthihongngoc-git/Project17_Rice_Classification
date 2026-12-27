# BÁO CÁO LỰA CHỌN MÔ HÌNH CUỐI CÙNG

## Project 17 – Rice Classification

## 1. Mục tiêu

Mục tiêu của giai đoạn lựa chọn mô hình là xác định thuật toán phù hợp để triển khai hệ thống phân loại hai giống gạo Cammeo và Osmancik dựa trên bảy đặc trưng hình thái.

Việc lựa chọn được thực hiện dựa trên kết quả Validation, Cross-Validation, độ phức tạp, thời gian huấn luyện, khả năng giải thích và kết quả phân tích lỗi của các mô hình.

## 2. Tiêu chí đánh giá

Các tiêu chí được sử dụng bao gồm:

- Accuracy.
- Precision-macro.
- Recall-macro.
- F1-macro.
- ROC-AUC.
- Độ lệch chuẩn của kết quả Cross-Validation.
- Khoảng cách giữa kết quả huấn luyện và đánh giá.
- Thời gian huấn luyện.
- Kích thước mô hình.
- Độ phức tạp và khả năng giải thích.
- Khả năng triển khai vào ứng dụng thực tế.

F1-macro được sử dụng làm chỉ số chính trong quá trình tối ưu tham số nhằm đánh giá cân bằng hiệu suất phân loại giữa hai lớp.

Quyết định triển khai cuối cùng được thực hiện dựa trên sự kết hợp của nhiều tiêu chí thay vì chỉ sử dụng một chỉ số duy nhất.

## 3. So sánh kết quả các mô hình

### 3.1. Hiệu suất phân loại

| Mô hình | Validation Accuracy | Validation F1 | Validation ROC-AUC | CV F1 |
|---|---:|---:|---:|---:|
| Decision Tree Depth 1 | 0.9177 | 0.9156 | 0.9141 | 0.9262 |
| Decision Tree Best Depth | 0.9177 | 0.9157 | 0.9664 | 0.9229 |
| Decision Tree Pruned | 0.9177 | 0.9157 | 0.9611 | 0.9227 |
| Decision Tree Pruned CV | 0.9177 | 0.9156 | 0.9236 | 0.9262 |
| Random Forest Original | 0.9264 | 0.9242 | 0.9694 | 0.9149 |
| Random Forest Tuned | 0.9194 | 0.9171 | 0.9704 | 0.9245 |

Random Forest Original đạt Accuracy và F1-macro cao nhất trên tập Validation.

Decision Tree Depth 1 và Decision Tree Pruned CV đạt F1-macro trung bình cao nhất trong thực nghiệm Cross-Validation.

Random Forest Tuned đạt ROC-AUC cao nhất trên tập Validation và có kết quả Cross-Validation tương đối tốt.

![Model Comparison](figures/37_updated_model_comparison.png)

### 3.2. So sánh độ phức tạp

| Mô hình | Số cây | Độ sâu trung bình | Tổng số nút | Kích thước (KiB) |
|---|---:|---:|---:|---:|
| Decision Tree Depth 1 | 1 | 1.00 | 3 | 2.43 |
| Decision Tree Best Depth | 1 | 3.00 | 15 | 3.74 |
| Decision Tree Pruned | 1 | 3.00 | 11 | 3.31 |
| Decision Tree Pruned CV | 1 | 2.00 | 5 | 2.65 |
| Random Forest Original | 100 | 16.42 | 31036 | 3446.73 |
| Random Forest Tuned | 100 | 5.00 | 5374 | 639.93 |

Các mô hình Decision Tree có cấu trúc đơn giản, kích thước nhỏ và khả năng giải thích trực tiếp thông qua các quy tắc phân chia.

Random Forest Original có độ phức tạp lớn nhất. Sau khi tối ưu, Random Forest Tuned giảm khoảng 82.68% tổng số nút và 81.43% kích thước mô hình so với cấu hình ban đầu.

### 3.3. So sánh thời gian huấn luyện

| Mô hình | Thời gian huấn luyện (giây) |
|---|---:|
| Decision Tree Depth 1 | 0.0057 |
| Decision Tree Best Depth | 0.0087 |
| Decision Tree Pruned | 0.0154 |
| Decision Tree Pruned CV | 0.0154 |
| Random Forest Original | 0.2408 |
| Random Forest Tuned | 0.2057 |

Decision Tree có thời gian huấn luyện thấp hơn đáng kể so với Random Forest.

Các giá trị thời gian được ghi nhận trong một lượt huấn luyện lại mô hình trên cùng môi trường thực nghiệm, chưa phải kết quả trung bình của nhiều lần đo.

## 4. Đánh giá khả năng tổng quát hóa

| Mô hình | Train Accuracy | Validation Accuracy | Accuracy Gap |
|---|---:|---:|---:|
| Decision Tree Depth 1 | 0.9310 | 0.9177 | 0.0133 |
| Decision Tree Best Depth | 0.9333 | 0.9177 | 0.0156 |
| Decision Tree Pruned | 0.9333 | 0.9177 | 0.0156 |
| Decision Tree Pruned CV | 0.9310 | 0.9177 | 0.0133 |
| Random Forest Original | 1.0000 | 0.9264 | 0.0736 |
| Random Forest Tuned | 0.9415 | 0.9194 | 0.0221 |

Random Forest Original đạt độ chính xác tuyệt đối trên tập Train nhưng có khoảng cách tương đối lớn so với tập Validation. Đây là dấu hiệu mô hình có thể học quá sát dữ liệu huấn luyện.

Việc giới hạn độ sâu của Random Forest giúp giảm Accuracy Gap từ 7.36 xuống 2.21 điểm phần trăm.

Đồng thời, F1-macro trung bình trên Cross-Validation tăng từ 0.9149 lên 0.9245.

Tuy nhiên, kết quả Cross-Validation của mô hình tối ưu được sử dụng trong quá trình lựa chọn tham số nên có thể mang tính lạc quan và không thay thế được đánh giá độc lập trên tập Test.

## 5. Kết quả phân tích lỗi

Kết quả Error Analysis trên tập Validation gồm 571 mẫu cho thấy:

- Random Forest Original phân loại sai 42 mẫu.
- Random Forest Tuned phân loại sai 46 mẫu.
- Mỗi mô hình Decision Tree phân loại sai 47 mẫu.
- Có 37 mẫu bị cả sáu mô hình phân loại sai.
- Có 518 mẫu được cả sáu mô hình phân loại đúng.

Các lỗi phân loại thường xuất hiện trong vùng có sự tương đồng về chiều dài trục chính, chu vi và diện tích giữa hai giống gạo.

Các mẫu Cammeo có kích thước nhỏ và các mẫu Osmancik có kích thước lớn so với nhóm dự đoán đúng thường xuất hiện trong nhóm bị phân loại sai.

![Error Regions](figures/40_error_scatter.png)

Kết quả này cho thấy việc tăng độ phức tạp của mô hình không nhất thiết giải quyết được toàn bộ các trường hợp khó phân loại.

## 6. Lựa chọn mô hình cuối cùng

Sau khi xem xét các kết quả thực nghiệm, Random Forest Tuned được lựa chọn làm mô hình cuối cùng để triển khai ứng dụng phân loại gạo.

### 6.1. Lý do lựa chọn

- Có F1-macro trên Validation cao hơn các mô hình Decision Tree.
- Có ROC-AUC cao nhất trên Validation, đạt 0.9704.
- Có F1-macro trung bình trên Cross-Validation đạt 0.9245.
- Giảm đáng kể dấu hiệu Overfitting so với Random Forest Original.
- Có khả năng kết hợp nhiều đặc trưng hình thái để thực hiện phân loại.
- Kích thước mô hình nhỏ hơn 1 MiB, thuận tiện cho việc triển khai ứng dụng Flask.

Random Forest Tuned không đạt kết quả cao nhất trên tất cả các chỉ số. Việc lựa chọn mô hình này dựa trên sự cân bằng giữa hiệu suất phân loại, khả năng tổng quát hóa và độ phức tạp.

### 6.2. Cấu hình mô hình cuối cùng

| Tham số | Giá trị |
|---|---|
| Thuật toán | RandomForestClassifier |
| n_estimators | 100 |
| max_depth | 5 |
| min_samples_leaf | 1 |
| min_samples_split | 2 |
| max_features | sqrt |
| criterion | gini |
| bootstrap | True |
| random_state | 42 |
| Số đặc trưng đầu vào | 7 |

File mô hình:

`models/random_forest_tuned.joblib`

### 6.3. Đặc trưng đầu vào

1. Area.
2. Perimeter.
3. Major_Axis_Length.
4. Minor_Axis_Length.
5. Eccentricity.
6. Convex_Area.
7. Extent.

Đầu ra của mô hình là một trong hai lớp:

- Cammeo.
- Osmancik.

Cột group_id không được sử dụng làm đặc trưng đầu vào.

## 7. Hạn chế của mô hình

- Vẫn tồn tại các trường hợp phân loại sai tại vùng đặc trưng tương đồng giữa hai giống gạo.
- Khả năng giải thích trực tiếp thấp hơn Decision Tree.
- Xác suất dự đoán chưa được hiệu chỉnh.
- Chưa kiểm chứng khả năng tổng quát hóa trên dữ liệu từ các nguồn thu thập khác.
- Mô hình chỉ được xây dựng để phân loại hai giống gạo Cammeo và Osmancik.
- Các kết quả Validation và Cross-Validation đã được sử dụng trong quá trình lựa chọn mô hình nên không được xem là đánh giá cuối cùng độc lập.

## 8. Nguyên tắc đánh giá cuối cùng

Sau khi lựa chọn mô hình, cấu hình và các tham số đã huấn luyện được giữ nguyên.

Mô hình Random Forest Tuned đã lưu sẽ được đánh giá trên tập Test độc lập gồm 572 mẫu.

Không thực hiện điều chỉnh tham số, lựa chọn lại đặc trưng hoặc thay đổi mô hình dựa trên kết quả Test.

Kết quả Test được sử dụng để đánh giá hiệu suất cuối cùng và hoàn thiện Model Card.

## 9. Kết luận

Random Forest Tuned được lựa chọn làm mô hình triển khai chính thức nhờ sự cân bằng giữa hiệu suất phân loại, độ phức tạp và khả năng tổng quát hóa.

Decision Tree Pruned CV được giữ lại làm mô hình đối chứng có cấu trúc đơn giản và khả năng giải thích tốt.

Giai đoạn tiếp theo là đánh giá mô hình cuối cùng trên tập Test, hoàn thiện tài liệu mô hình và xây dựng ứng dụng phân loại gạo bằng Flask.