# RANDOM FOREST EXPERIMENT REPORT

## Project 17 – Rice Classification

## 1. Mục tiêu thực nghiệm

Thực nghiệm được thực hiện nhằm xây dựng và đánh giá mô hình Random Forest trong bài toán phân loại hai giống gạo Cammeo và Osmancik.

Random Forest là thuật toán học máy tổ hợp (Ensemble Learning), kết hợp nhiều cây quyết định để đưa ra kết quả dự đoán cuối cùng. Việc sử dụng nhiều cây được kỳ vọng giúp cải thiện khả năng phân loại, tăng tính ổn định và hạn chế hiện tượng overfitting so với Decision Tree đơn lẻ.

Các mục tiêu chính:

- Xây dựng mô hình Random Forest.
- Khảo sát ảnh hưởng của các siêu tham số.
- Lựa chọn cấu hình tốt nhất trên tập Validation.
- Phân tích mức độ quan trọng của các đặc trưng.
- So sánh Random Forest với các mô hình Decision Tree đã xây dựng.
- Đánh giá khả năng tổng quát hóa của mô hình.

## 2. Dữ liệu và thiết lập thực nghiệm

### 2.1. Dataset

Sử dụng bộ dữ liệu Rice Cammeo and Osmancik từ UCI Machine Learning Repository.

Thông tin dữ liệu:

| Thông tin | Giá trị |
|---|---:|
| Tổng số mẫu | 3.810 |
| Số đặc trưng | 7 |
| Số lớp | 2 |
| Train | 2.667 |
| Validation | 571 |
| Test | 572 |

Bảy đặc trưng đầu vào gồm:

1. Area
2. Perimeter
3. Major_Axis_Length
4. Minor_Axis_Length
5. Eccentricity
6. Convex_Area
7. Extent

Nhãn phân loại là Class, gồm Cammeo và Osmancik.

Tập Test được giữ riêng và không sử dụng trong quá trình huấn luyện, khảo sát tham số hoặc lựa chọn mô hình.

### 2.2. Thuật toán

Sử dụng RandomForestClassifier trong thư viện Scikit-learn.

Các thiết lập cố định:

- Criterion: Gini.
- Random state: 42.
- Bootstrap: True.
- N_jobs: -1.

### 2.3. Các siêu tham số khảo sát

Thực nghiệm khảo sát ba nhóm siêu tham số:

| Tham số | Giá trị |
|---|---|
| n_estimators | 50, 100, 200 |
| max_depth | 3, 5, 10, None |
| max_features | sqrt, None |

Tổng số cấu hình:

3 × 4 × 2 = 24 cấu hình.

### 2.4. Chỉ số đánh giá

Các chỉ số sử dụng:

- Accuracy: Tỷ lệ dự đoán chính xác.
- Precision-macro: Độ chính xác trung bình giữa các lớp.
- Recall-macro: Khả năng nhận diện trung bình giữa các lớp.
- F1-macro: Trung bình F1-score giữa các lớp.
- ROC-AUC: Khả năng phân biệt hai lớp.
- Accuracy Gap: Chênh lệch Accuracy giữa Train và Validation.

Tiêu chí lựa chọn mô hình là Validation F1-macro cao nhất. Khi các cấu hình có cùng F1-macro, ưu tiên cấu hình có ít nút hơn và ít cây hơn.

## 3. Kết quả khảo sát 24 cấu hình

Sau khi thực hiện huấn luyện, cả 24 cấu hình đều chạy thành công.

Một số cấu hình tiêu biểu:

| ID | Trees | Max Depth | Max Features | Val Accuracy | Val F1 |
|---:|---:|---:|---|---:|---:|
| 5 | 50 | 10 | sqrt | 92,29% | 92,07% |
| 11 | 100 | 5 | sqrt | 91,94% | 91,71% |
| 15 | 100 | None | sqrt | 92,64% | 92,42% |
| 19 | 200 | 5 | sqrt | 91,94% | 91,72% |
| 23 | 200 | None | sqrt | 92,47% | 92,25% |

Kết quả cho thấy cấu hình số 15 đạt F1-macro cao nhất trên tập Validation.

### 3.1. Nhận xét

Số lượng cây tăng không đồng nghĩa với việc hiệu quả phân loại luôn được cải thiện.

Cấu hình sử dụng 100 cây đạt kết quả tốt hơn cấu hình 200 cây trong thực nghiệm này.

Ngoài ra, việc sử dụng max_features = sqrt cho kết quả tốt ở nhiều cấu hình so với việc sử dụng toàn bộ đặc trưng tại mỗi nút phân chia.

Đối với max_depth, các cấu hình không giới hạn độ sâu có thể đạt kết quả Validation tốt nhưng cũng có chênh lệch lớn giữa Train và Validation.

## 4. Cấu hình Random Forest tốt nhất

Cấu hình được lựa chọn là Configuration ID 15.

| Thông số | Giá trị |
|---|---:|
| Configuration ID | 15 |
| n_estimators | 100 |
| max_depth | None |
| max_features | sqrt |
| criterion | gini |
| random_state | 42 |
| Mean Tree Depth | 16,42 |
| Mean Tree Leaves | 155,68 |
| Total Nodes | 31.036 |

### 4.1. Kết quả đánh giá

| Chỉ số | Train | Validation |
|---|---:|---:|
| Accuracy | 100,00% | 92,64% |
| Precision-macro | - | 92,92% |
| Recall-macro | - | 92,07% |
| F1-macro | - | 92,42% |
| ROC-AUC | - | 96,94% |

Accuracy Gap:

100% - 92,64% = 7,36 điểm phần trăm.

### 4.2. Nhận xét

Mô hình đạt kết quả phân loại tốt trên tập Validation với Accuracy 92,64% và F1-macro 92,42%.

ROC-AUC đạt 96,94%, cho thấy khả năng phân biệt hai giống gạo tương đối tốt.

Tuy nhiên, Accuracy trên tập Train đạt 100%, trong khi Validation chỉ đạt 92,64%. Khoảng cách 7,36 điểm phần trăm cho thấy mô hình có dấu hiệu overfitting.

Do đó, mặc dù cấu hình số 15 có kết quả Validation tốt nhất theo tiêu chí đã đặt ra, vẫn cần xem xét thêm khả năng tổng quát hóa.

## 5. Phân tích Confusion Matrix

Ma trận nhầm lẫn trên tập Validation:

| Actual / Predicted | Cammeo | Osmancik |
|---|---:|---:|
| Cammeo | 215 | 29 |
| Osmancik | 13 | 314 |

Tổng số mẫu dự đoán đúng:

215 + 314 = 529 mẫu.

Tổng số mẫu dự đoán sai:

29 + 13 = 42 mẫu.

Accuracy:

529 / 571 × 100 = 92,64%.

### 5.1. Phân tích theo từng lớp

Đối với lớp Cammeo:

- Tổng số mẫu thực tế: 244.
- Dự đoán đúng: 215.
- Dự đoán nhầm thành Osmancik: 29.
- Recall: khoảng 88,11%.

Đối với lớp Osmancik:

- Tổng số mẫu thực tế: 327.
- Dự đoán đúng: 314.
- Dự đoán nhầm thành Cammeo: 13.
- Recall: khoảng 96,02%.

### 5.2. Nhận xét

Mô hình nhận diện Osmancik tốt hơn Cammeo xét theo Recall.

Số lượng mẫu Cammeo bị phân loại nhầm cao hơn số lượng mẫu Osmancik bị phân loại nhầm.

Điều này cho thấy một số mẫu Cammeo có đặc điểm hình thái tương đối gần với Osmancik, khiến mô hình gặp khó khăn trong quá trình phân loại.

## 6. Phân tích Feature Importance

### 6.1. Impurity-based Feature Importance

Kết quả mức độ quan trọng của các đặc trưng:

| Xếp hạng | Feature | Importance |
|---:|---|---:|
| 1 | Perimeter | 0,278576 |
| 2 | Major_Axis_Length | 0,267092 |
| 3 | Area | 0,173276 |
| 4 | Convex_Area | 0,122904 |
| 5 | Eccentricity | 0,086035 |
| 6 | Minor_Axis_Length | 0,041104 |
| 7 | Extent | 0,031014 |

Perimeter là đặc trưng có mức độ quan trọng cao nhất, chiếm khoảng 27,86%.

Major_Axis_Length đứng thứ hai với khoảng 26,71%.

Area và Convex_Area cũng đóng góp đáng kể vào quá trình phân loại.

Ngược lại, Extent và Minor_Axis_Length có mức độ quan trọng thấp hơn trong mô hình.

### 6.2. Permutation Importance

Kết quả đánh giá trên tập Validation:

| Xếp hạng | Feature | Importance Mean | Importance STD |
|---:|---|---:|---:|
| 1 | Major_Axis_Length | 0,064026 | 0,007716 |
| 2 | Perimeter | 0,060731 | 0,009017 |
| 3 | Eccentricity | 0,017002 | 0,004622 |
| 4 | Convex_Area | 0,013888 | 0,004929 |
| 5 | Area | 0,009505 | 0,003681 |
| 6 | Extent | 0,005187 | 0,002296 |
| 7 | Minor_Axis_Length | 0,003923 | 0,003254 |

### 6.3. So sánh hai phương pháp

Hai phương pháp đều cho thấy Perimeter và Major_Axis_Length là những đặc trưng quan trọng đối với bài toán phân loại.

Tuy nhiên, thứ tự xếp hạng có sự khác biệt:

- Impurity-based Importance xếp Perimeter đứng đầu.
- Permutation Importance xếp Major_Axis_Length đứng đầu.

Sự khác biệt này xuất phát từ cách tính toán của hai phương pháp.

Impurity-based Importance đánh giá mức độ giảm độ không thuần nhất trong quá trình xây dựng cây.

Permutation Importance đánh giá mức suy giảm hiệu quả dự đoán khi xáo trộn một đặc trưng trên tập Validation.

Do đó, việc kết hợp hai phương pháp giúp đánh giá toàn diện hơn vai trò của các đặc trưng.

## 7. So sánh Random Forest và Decision Tree

Kết quả trên tập Validation:

| Model | Accuracy | Precision | Recall | F1-macro | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Decision Tree Depth 1 | 91,77% | 91,74% | 91,41% | 91,56% | 91,41% |
| Decision Tree Best Depth | 91,77% | 91,69% | 91,46% | 91,57% | 96,64% |
| Decision Tree Pruned | 91,77% | 91,69% | 91,46% | 91,57% | 96,11% |
| Random Forest | 92,64% | 92,92% | 92,07% | 92,42% | 96,94% |

### 7.1. Nhận xét

Random Forest đạt kết quả tốt nhất trong bốn mô hình xét theo Accuracy, Precision-macro, Recall-macro, F1-macro và ROC-AUC trên tập Validation.

So với Decision Tree Pruned:

- Accuracy tăng khoảng 0,87 điểm phần trăm.
- F1-macro tăng khoảng 0,85 điểm phần trăm.
- ROC-AUC tăng khoảng 0,83 điểm phần trăm.

Tuy nhiên, Random Forest có độ phức tạp cao hơn do phải kết hợp nhiều cây quyết định.

Decision Tree Pruned có cấu trúc đơn giản hơn và Generalization Gap thấp hơn.

Do đó, Random Forest có lợi thế về hiệu quả phân loại, trong khi Decision Tree Pruned có lợi thế về tính đơn giản và khả năng giải thích.

## 8. Phân tích Overfitting và khả năng tổng quát hóa

So sánh Accuracy giữa Train và Validation:

| Model | Train Accuracy | Validation Accuracy | Accuracy Gap |
|---|---:|---:|---:|
| Decision Tree Depth 1 | 93,10% | 91,77% | 1,33% |
| Decision Tree Best Depth | 93,33% | 91,77% | 1,56% |
| Decision Tree Pruned | 93,33% | 91,77% | 1,56% |
| Random Forest | 100,00% | 92,64% | 7,36% |

Random Forest có độ chính xác trên tập Train rất cao nhưng khoảng cách giữa Train và Validation lớn hơn các mô hình Decision Tree.

Điều này cho thấy mô hình có dấu hiệu học quá sát dữ liệu huấn luyện.

Mặc dù đạt hiệu quả phân loại tốt hơn trên Validation, khả năng tổng quát hóa của Random Forest cần được xem xét thêm.

Trong các thực nghiệm tiếp theo, có thể khảo sát các cấu hình giới hạn độ sâu, tăng mức kiểm soát số mẫu tại mỗi nút hoặc điều chỉnh các tham số khác nhằm cải thiện sự cân bằng giữa hiệu quả và độ phức tạp.

## 9. Phân tích biểu đồ

### 9.1. Random Forest Accuracy

![Random Forest Accuracy](figures/24_random_forest_accuracy.png)

Biểu đồ thể hiện sự thay đổi Accuracy trên tập Train và Validation của 24 cấu hình.

Kết quả cho thấy Accuracy trên Train có xu hướng tăng khi cây được phép phát triển sâu hơn.

Tuy nhiên, Accuracy trên Validation không tăng tương ứng ở tất cả cấu hình.

Cấu hình số 15 đạt Validation Accuracy cao nhất là 92,64%.

### 9.2. Random Forest F1-macro

![Random Forest F1-macro](figures/25_random_forest_f1_macro.png)

Biểu đồ thể hiện F1-macro trên hai tập dữ liệu.

Cấu hình số 15 đạt F1-macro cao nhất, khoảng 0,9242.

Đây là cơ sở để lựa chọn mô hình Random Forest tốt nhất.

### 9.3. Hyperparameter Heatmap

![Random Forest Heatmap](figures/26_random_forest_heatmap.png)

Biểu đồ Heatmap thể hiện ảnh hưởng của n_estimators và max_depth đến Validation F1-macro, với hai trường hợp max_features.

Qua biểu đồ có thể quan sát sự khác biệt về hiệu quả giữa các cấu hình.

Không có một quy luật tăng liên tục khi tăng số cây hoặc độ sâu.

### 9.4. Generalization Gap

![Random Forest Generalization Gap](figures/27_random_forest_generalization_gap.png)

Biểu đồ thể hiện chênh lệch Accuracy giữa Train và Validation.

Một số cấu hình không giới hạn độ sâu có Generalization Gap lớn.

Cấu hình số 15 có Generalization Gap khoảng 7,36 điểm phần trăm, cho thấy dấu hiệu overfitting.

### 9.5. Feature Importance

![Random Forest Feature Importance](figures/28_random_forest_feature_importance.png)

Perimeter và Major_Axis_Length là hai đặc trưng có mức độ quan trọng cao nhất theo phương pháp Impurity-based Importance.

Kết quả cho thấy các đặc điểm liên quan đến kích thước và hình dạng hạt gạo có đóng góp đáng kể vào quá trình phân loại.

### 9.6. Permutation Importance

![Random Forest Permutation Importance](figures/29_random_forest_permutation_importance.png)

Major_Axis_Length và Perimeter tiếp tục là hai đặc trưng có ảnh hưởng lớn nhất khi đánh giá bằng Permutation Importance.

Điều này củng cố nhận xét về vai trò của hai đặc trưng trong mô hình.

### 9.7. Confusion Matrix

![Random Forest Confusion Matrix](figures/30_random_forest_confusion_matrix.png)

Mô hình dự đoán đúng 529 trên tổng số 571 mẫu Validation.

Có 42 mẫu bị phân loại sai, trong đó 29 mẫu Cammeo bị nhầm thành Osmancik và 13 mẫu Osmancik bị nhầm thành Cammeo.

### 9.8. ROC Curve Comparison

![Random Forest ROC Comparison](figures/31_random_forest_roc_comparison.png)

Biểu đồ ROC thể hiện khả năng phân biệt hai lớp của các mô hình.

Random Forest đạt ROC-AUC khoảng 0,9694, cao hơn Decision Tree Depth 1, Best Depth và Pruned trong thực nghiệm này.

### 9.9. Model Comparison

![Random Forest Model Comparison](figures/32_random_forest_model_comparison.png)

Biểu đồ tổng hợp Accuracy, F1-macro và ROC-AUC của bốn mô hình.

Random Forest đạt kết quả cao nhất trên cả ba chỉ số.

Tuy nhiên, cần cân nhắc thêm độ phức tạp và khả năng tổng quát hóa khi lựa chọn mô hình cuối cùng.

## 10. Kết luận

Thực nghiệm đã xây dựng thành công mô hình Random Forest để phân loại hai giống gạo Cammeo và Osmancik.

Thông qua khảo sát 24 cấu hình, mô hình được lựa chọn có các thông số:

- n_estimators = 100.
- max_depth = None.
- max_features = sqrt.
- Validation Accuracy = 92,64%.
- Validation F1-macro = 92,42%.
- Validation ROC-AUC = 96,94%.

Kết quả cho thấy Random Forest cải thiện hiệu quả phân loại so với các mô hình Decision Tree đã thực hiện trước đó.

Đặc biệt, Perimeter và Major_Axis_Length là hai đặc trưng có vai trò nổi bật trong quá trình phân loại.

Tuy nhiên, mô hình vẫn có dấu hiệu overfitting với Generalization Gap khoảng 7,36 điểm phần trăm.

Do đó, cần tiếp tục đánh giá và so sánh các mô hình trước khi đưa ra lựa chọn cuối cùng.

Tập Test vẫn được giữ riêng, chưa được sử dụng trong thực nghiệm này.

## 11. Các sản phẩm đầu ra

### Mô hình

- models/random_forest_best.joblib

### Kết quả thực nghiệm

- reports/results/random_forest_experiment.csv
- reports/results/best_random_forest_summary.json
- reports/results/random_forest_classification_report.csv
- reports/results/random_forest_feature_importance.csv
- reports/results/random_forest_permutation_importance.csv
- reports/results/random_forest_model_comparison.csv

### Biểu đồ

- figures/24_random_forest_accuracy.png
- figures/25_random_forest_f1_macro.png
- figures/26_random_forest_heatmap.png
- figures/27_random_forest_generalization_gap.png
- figures/28_random_forest_feature_importance.png
- figures/29_random_forest_permutation_importance.png
- figures/30_random_forest_confusion_matrix.png
- figures/31_random_forest_roc_comparison.png
- figures/32_random_forest_model_comparison.png

### Trạng thái

Completed.

### Công việc tiếp theo

- Tiếp tục khảo sát và so sánh các mô hình.
- Lựa chọn mô hình cuối cùng dựa trên tập Validation.
- Đánh giá mô hình cuối cùng trên tập Test sau khi hoàn tất lựa chọn.
- Xây dựng API và giao diện ứng dụng.
- Hoàn thiện Model Card và báo cáo tổng kết dự án.