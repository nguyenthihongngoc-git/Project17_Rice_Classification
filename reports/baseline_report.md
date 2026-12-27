# PROJECT 17 - BASELINE REPORT

## 1. Mục tiêu

Xây dựng các mô hình phân loại cơ sở để tạo
mốc so sánh với những mô hình phức tạp hơn
trong bài toán phân loại hai giống gạo
Cammeo và Osmancik.

## 2. Dữ liệu thực nghiệm

- Tập Train: 2667 mẫu.
- Tập Validation: 571 mẫu.
- Tập Test: 572 mẫu (chưa sử dụng).
- Số đặc trưng đầu vào: 7.
- Số lớp phân loại: 2.
- Random state: 42.

## 3. Phương pháp thực nghiệm

### 3.1. Majority Class

Sử dụng DummyClassifier với chiến lược
most_frequent. Mô hình luôn dự đoán lớp
chiếm đa số trong tập huấn luyện.

### 3.2. Decision Tree Depth 1

Cấu hình mô hình:

- criterion: gini
- max_depth: 1
- random_state: 42

Mô hình sử dụng một nút phân chia và hai
nút lá để thực hiện phân loại.

## 4. Kết quả thực nghiệm

### 4.1. Kết quả trên tập Train

| Model | Accuracy | Precision-macro | Recall-macro | F1-macro | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority Class | 0.5722 | 0.2861 | 0.5000 | 0.3639 | 0.5000 |
| Decision Tree Depth 1 | 0.9310 | 0.9304 | 0.9284 | 0.9294 | 0.9284 |

### 4.2. Kết quả trên tập Validation

| Model | Accuracy | Precision-macro | Recall-macro | F1-macro | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority Class | 0.5727 | 0.2863 | 0.5000 | 0.3641 | 0.5000 |
| Decision Tree Depth 1 | 0.9177 | 0.9174 | 0.9141 | 0.9156 | 0.9141 |

## 5. Phân tích kết quả

Majority Class đạt Accuracy 57.27% trên
tập Validation nhưng không nhận diện được
các mẫu thuộc giống Cammeo.

F1-macro chỉ đạt 36.41% và ROC-AUC bằng
0.5, cho thấy mô hình không có khả năng
phân biệt hai lớp.

Decision Tree Depth 1 đạt Accuracy 91.77%
và F1-macro 91.56% trên tập Validation.

So với Majority Class, Accuracy tăng
34.50 điểm phần trăm và F1-macro tăng
55.15 điểm phần trăm.

Kết quả cho thấy các đặc trưng hình học
có giá trị trong bài toán phân loại
hai giống gạo.

## 6. Phân tích cấu trúc cây quyết định

- Đặc trưng được chọn: Major_Axis_Length.
- Ngưỡng phân chia: 192.169128.
- Độ sâu cây: 1.
- Số nút lá: 2.

Kết quả phù hợp với phân tích EDA, trong
đó chiều dài trục chính là một trong
những đặc trưng có sự khác biệt rõ
giữa Cammeo và Osmancik.

## 7. Đánh giá khả năng tổng quát hóa

Decision Tree Depth 1 đạt Accuracy
93.10% trên tập Train và 91.77% trên
tập Validation.

Mức chênh lệch là 1.33 điểm phần trăm.

Kết quả chưa cho thấy dấu hiệu quá khớp
nghiêm trọng trên các tập dữ liệu hiện tại.

## 8. Biểu đồ thực nghiệm

### Majority Class Confusion Matrix

![Majority Class](figures/06_majority_confusion_matrix.png)

### Decision Tree Confusion Matrix

![Decision Tree](figures/07_tree_depth1_confusion_matrix.png)

### Decision Tree Structure

![Tree Depth 1](figures/08_decision_tree_depth1.png)

### Baseline Comparison

![Baseline Comparison](figures/09_baseline_comparison.png)

## 9. Kết luận

Decision Tree Depth 1 có hiệu quả phân
loại tốt hơn Majority Class trên toàn bộ
các chỉ số đánh giá.

Mô hình Decision Tree Depth 1 được sử
dụng làm mốc so sánh cho các thực nghiệm
tiếp theo.

Các giai đoạn tiếp theo sẽ khảo sát độ
sâu của cây, thực hiện Cost Complexity
Pruning và xây dựng Random Forest.

Tập Test tiếp tục được giữ riêng cho
giai đoạn đánh giá mô hình cuối cùng.
