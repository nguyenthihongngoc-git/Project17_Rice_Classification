# PROJECT 17 - DECISION TREE DEPTH EXPERIMENT

## 1. Mục tiêu

Khảo sát ảnh hưởng của tham số max_depth
đến hiệu quả phân loại hai giống gạo
Cammeo và Osmancik.

Phân tích mối quan hệ giữa độ phức tạp
của cây quyết định và khả năng tổng quát
hóa của mô hình.

Lựa chọn độ sâu phù hợp dựa trên chỉ số
F1-macro của tập Validation.

## 2. Thiết lập thực nghiệm

- Thuật toán: Decision Tree Classifier.
- Criterion: Gini.
- Random state: 42.
- Số đặc trưng: 7.
- Tập Train: 2667 mẫu.
- Tập Validation: 571 mẫu.
- Tập Test: 572 mẫu, chưa sử dụng.
- Số cấu hình thực nghiệm: 13.

Các giá trị max_depth được khảo sát:

1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
15, 20 và None.

## 3. Kết quả thực nghiệm

| Max depth | Actual depth | Leaves | Train Accuracy | Validation Accuracy | Validation F1-macro | Accuracy Gap |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2 | 0.9310 | 0.9177 | 0.9156 | 0.0133 |
| 2 | 2 | 4 | 0.9310 | 0.9177 | 0.9156 | 0.0133 |
| 3 | 3 | 8 | 0.9333 | 0.9177 | 0.9157 | 0.0156 |
| 4 | 4 | 14 | 0.9370 | 0.9142 | 0.9120 | 0.0228 |
| 5 | 5 | 23 | 0.9426 | 0.8984 | 0.8963 | 0.0442 |
| 6 | 6 | 37 | 0.9516 | 0.9037 | 0.9012 | 0.0480 |
| 7 | 7 | 54 | 0.9565 | 0.9002 | 0.8976 | 0.0563 |
| 8 | 8 | 74 | 0.9629 | 0.8984 | 0.8955 | 0.0645 |
| 9 | 9 | 94 | 0.9708 | 0.9019 | 0.8990 | 0.0688 |
| 10 | 10 | 114 | 0.9760 | 0.8914 | 0.8885 | 0.0846 |
| 15 | 15 | 178 | 0.9940 | 0.8879 | 0.8846 | 0.1061 |
| 20 | 19 | 196 | 1.0000 | 0.8739 | 0.8705 | 0.1261 |
| None | 19 | 196 | 1.0000 | 0.8739 | 0.8705 | 0.1261 |

## 4. Phân tích kết quả

### 4.1. Ảnh hưởng của độ sâu đến Accuracy

![Depth Accuracy](figures/10_depth_accuracy.png)

Khi tăng độ sâu của cây, Accuracy trên
tập Train tăng từ 93.10% lên 100%.

Tuy nhiên, Accuracy trên tập Validation
không tăng tương ứng mà có xu hướng giảm
khi độ sâu vượt quá 3.

Tại max_depth = 20 và None, Accuracy
trên Train đạt 100% nhưng trên Validation
chỉ đạt 87.39%.

Kết quả cho thấy tăng độ phức tạp của
cây không đồng nghĩa với cải thiện
khả năng phân loại dữ liệu mới.

### 4.2. Ảnh hưởng của độ sâu đến F1-macro

![Depth F1](figures/11_depth_f1_macro.png)

F1-macro trên tập Validation đạt giá trị
cao nhất tại max_depth = 3, tương ứng
với 0.9156856646.

Tuy nhiên, mức cải thiện F1-macro so với
cây có độ sâu 1 tương đối nhỏ.

ROC-AUC tăng từ 0.9141 lên 0.9664,
cho thấy khả năng phân biệt hai lớp
theo điểm dự đoán được cải thiện.

### 4.3. Phân tích độ phức tạp

![Model Complexity](figures/12_depth_complexity.png)

Số nút lá tăng từ 2 tại max_depth = 1
lên 196 khi cây không giới hạn độ sâu.

Cây có max_depth = 3 gồm 8 nút lá,
giảm khoảng 95.92% số nút lá so với
cây không giới hạn độ sâu.

Cấu hình max_depth = 20 và None đều
có độ sâu thực tế bằng 19.

### 4.4. Phân tích Underfitting và Overfitting

![Generalization Gap](figures/13_depth_generalization_gap.png)

Cây có độ sâu 1 và 2 vẫn đạt Accuracy
91.77% trên tập Validation.

Do đó, chưa có bằng chứng rõ ràng về
hiện tượng Underfitting nghiêm trọng
ở hai cấu hình này.

Từ độ sâu 4 trở đi, chênh lệch giữa
Train và Validation có xu hướng tăng.

Tại max_depth = 20 và None, chênh lệch
Accuracy đạt 12.61 điểm phần trăm.

Đây là dấu hiệu rõ ràng của hiện tượng
Overfitting. Mô hình học quá sát dữ liệu
huấn luyện và giảm khả năng tổng quát hóa.

## 5. Lựa chọn cấu hình phù hợp

Cấu hình được lựa chọn:

- Max depth: 3.
- Actual depth: 3.
- Number of leaves: 8.
- Train Accuracy: 0.9333.
- Validation Accuracy: 0.9177.
- Validation Precision-macro: 0.9169.
- Validation Recall-macro: 0.9146.
- Validation F1-macro: 0.9157.
- Validation ROC-AUC: 0.9664.
- Accuracy Gap: 0.0156.

Mô hình được lựa chọn dựa trên F1-macro
cao nhất trên tập Validation trong
phạm vi 13 cấu hình thực nghiệm.

## 6. Trực quan hóa mô hình được lựa chọn

### 6.1. Confusion Matrix

![Best Depth Confusion Matrix](figures/14_best_depth_confusion_matrix.png)

### 6.2. Decision Tree Structure

![Best Depth Tree](figures/15_best_depth_tree.png)

## 7. So sánh với Baseline

| Metric | Depth 1 | Depth 3 |
|---|---:|---:|
| Validation Accuracy | 0.9177 | 0.9177 |
| Validation Precision-macro | 0.9174 | 0.9169 |
| Validation Recall-macro | 0.9141 | 0.9146 |
| Validation F1-macro | 0.9156 | 0.9157 |
| Validation ROC-AUC | 0.9141 | 0.9664 |
| Number of Leaves | 2 | 8 |

Decision Tree Depth 3 có Accuracy bằng
với mô hình Baseline Depth 1.

F1-macro được cải thiện nhẹ, trong khi
ROC-AUC tăng đáng kể.

Tuy nhiên, Depth 1 có cấu trúc đơn giản
hơn và vẫn đạt hiệu quả phân loại tốt.

## 8. Kết luận

Giới hạn độ sâu là một phương pháp
kiểm soát độ phức tạp của cây quyết định
và hạn chế hiện tượng Overfitting.

Trong 13 cấu hình khảo sát, max_depth = 3
đạt F1-macro cao nhất trên Validation.

Đây là cấu hình được lựa chọn cho giai
đoạn khảo sát độ sâu, chưa phải mô hình
cuối cùng của dự án.

Các thực nghiệm tiếp theo sẽ áp dụng
Cost Complexity Pruning và Random Forest
để tiếp tục cải thiện hiệu quả mô hình.

Tập Test được giữ riêng để đánh giá
mô hình cuối cùng sau khi hoàn tất
quá trình lựa chọn cấu hình.