# ERROR ANALYSIS REPORT

## Project 17 – Rice Classification

## 1. Mục tiêu

Thực nghiệm phân tích lỗi được thực hiện nhằm xác định những mẫu gạo bị phân loại sai, đánh giá sự khác biệt về đặc trưng hình thái giữa nhóm dự đoán đúng và nhóm dự đoán sai, đồng thời phân tích những hạn chế của các mô hình Decision Tree và Random Forest.

## 2. Phương pháp thực hiện

Phân tích được thực hiện trên tập Validation gồm 571 mẫu, trong đó có 244 mẫu Cammeo và 327 mẫu Osmancik.

Sáu mô hình được sử dụng:

- Decision Tree Depth 1.
- Decision Tree Best Depth.
- Decision Tree Pruned.
- Decision Tree Pruned CV.
- Random Forest Original.
- Random Forest Tuned.

Tất cả mô hình sử dụng thống nhất bảy đặc trưng hình thái. Cột group_id không được sử dụng làm đặc trưng đầu vào.

Nội dung phân tích bao gồm số lượng mẫu dự đoán sai, tỷ lệ sai theo từng lớp, sự trùng lặp lỗi giữa các mô hình, phân bố đặc trưng và xác suất dự đoán.

Tập Test không được sử dụng trong thực nghiệm này.

## 3. Kết quả phân loại

| Model | Correct | Incorrect | Error Rate |
|---|---:|---:|---:|
| DT Depth 1 | 524 | 47 | 8.23% |
| DT Best Depth | 524 | 47 | 8.23% |
| DT Pruned | 524 | 47 | 8.23% |
| DT Pruned CV | 524 | 47 | 8.23% |
| RF Original | 529 | 42 | 7.36% |
| RF Tuned | 525 | 46 | 8.06% |

Random Forest Original đạt tỷ lệ lỗi thấp nhất trên tập Validation. Tuy nhiên, sự chênh lệch về số lượng mẫu dự đoán đúng giữa các mô hình tương đối nhỏ.

## 4. Phân tích lỗi theo từng lớp

| Model | Cammeo Error Rate | Osmancik Error Rate |
|---|---:|---:|
| DT Depth 1 | 11.07% | 6.12% |
| DT Best Depth | 10.66% | 6.42% |
| DT Pruned | 10.66% | 6.42% |
| DT Pruned CV | 11.07% | 6.12% |
| RF Original | 11.89% | 3.98% |
| RF Tuned | 11.89% | 5.20% |

Tất cả mô hình đều có tỷ lệ phân loại sai Cammeo cao hơn Osmancik. Random Forest Original nhận diện Osmancik tốt nhất, trong khi Decision Tree Best Depth và Decision Tree Pruned có tỷ lệ lỗi thấp nhất đối với Cammeo.

## 5. Phân tích các mẫu sai chung

Trong tổng số 571 mẫu Validation:

- 518 mẫu được cả sáu mô hình dự đoán đúng.
- 53 mẫu bị ít nhất một mô hình dự đoán sai.
- 37 mẫu bị cả sáu mô hình dự đoán sai.
- 16 mẫu chỉ bị một số mô hình dự đoán sai.

Số mẫu bị tất cả mô hình phân loại sai chiếm 69.81% tổng số mẫu có ít nhất một dự đoán sai.

Kết quả cho thấy nhiều mô hình gặp khó khăn trên cùng một nhóm mẫu dữ liệu.

![Error Overlap Matrix](figures/38_error_overlap_matrix.png)

## 6. Phân tích vùng đặc trưng bị phân loại sai

![Major Axis Length and Perimeter](figures/40_error_scatter.png)

Biểu đồ phân tán cho thấy Major Axis Length và Perimeter có mối tương quan thuận rõ rệt.

Các mẫu Osmancik chủ yếu tập trung ở vùng có chiều dài trục chính và chu vi thấp, trong khi Cammeo tập trung ở vùng có giá trị cao hơn.

Quan sát biểu đồ cho thấy nhiều mẫu bị phân loại sai tập trung trong vùng Major Axis Length khoảng 180–200 và Perimeter khoảng 430–475.

Đây là vùng chuyển tiếp có sự tương đồng về đặc trưng hình thái giữa hai giống gạo. Các khoảng giá trị trên được ước lượng từ biểu đồ.

Ngưỡng phân chia Major Axis Length của Decision Tree Depth 1 là khoảng 192.1691, nằm trong vùng tập trung nhiều lỗi phân loại.

![Area and Eccentricity](figures/41_error_scatter.png)

![Major Axis and Minor Axis](figures/42_error_scatter.png)

## 7. Phân tích đặc trưng của các mẫu dự đoán sai

Random Forest Tuned được sử dụng để phân tích chi tiết sự khác biệt giữa nhóm dự đoán đúng và nhóm dự đoán sai trong từng lớp.

### 7.1. Cammeo

| Feature | Correct Mean | Incorrect Mean |
|---|---:|---:|
| Area | 14383.3349 | 11967.3448 |
| Perimeter | 491.4116 | 443.9056 |
| Major_Axis_Length | 207.5846 | 185.8733 |
| Minor_Axis_Length | 89.2048 | 82.9196 |
| Eccentricity | 0.9022 | 0.8944 |
| Convex_Area | 14711.6279 | 12232.8276 |
| Extent | 0.6511 | 0.6396 |

Các mẫu Cammeo bị phân loại sai có giá trị trung bình thấp hơn ở cả bảy đặc trưng. Trong đó, Area, Convex Area và Major Axis Length có sự khác biệt tương đối rõ rệt.

Các mẫu này có xu hướng mang đặc điểm kích thước gần với giống Osmancik.

### 7.2. Osmancik

| Feature | Correct Mean | Incorrect Mean |
|---|---:|---:|
| Area | 11394.3677 | 13293.5882 |
| Perimeter | 426.3327 | 469.7842 |
| Major_Axis_Length | 175.1349 | 197.5353 |
| Minor_Axis_Length | 83.8587 | 86.7868 |
| Eccentricity | 0.8767 | 0.8978 |
| Convex_Area | 11639.8710 | 13579.5882 |
| Extent | 0.6690 | 0.6099 |

Các mẫu Osmancik bị phân loại sai có xu hướng sở hữu diện tích, chu vi và chiều dài lớn hơn so với nhóm dự đoán đúng.

Sự thay đổi này làm cho đặc trưng hình thái của chúng gần với giống Cammeo hơn.

![Feature Distribution by Error Status](figures/44_error_feature_boxplots.png)

## 8. Phân tích xác suất dự đoán

| Model | Correct Confidence | Incorrect Confidence | High-confidence Errors |
|---|---:|---:|---:|
| DT Depth 1 | 0.9311 | 0.9310 | 47 |
| DT Best Depth | 0.9443 | 0.8186 | 11 |
| DT Pruned | 0.9409 | 0.8124 | 11 |
| DT Pruned CV | 0.9384 | 0.8977 | 41 |
| RF Original | 0.9384 | 0.8202 | 13 |
| RF Tuned | 0.9389 | 0.8071 | 18 |

High-confidence Errors là số mẫu dự đoán sai có xác suất dự đoán lớn nhất từ 0.90 trở lên.

Decision Tree Depth 1 có mức confidence trung bình gần như giống nhau giữa nhóm dự đoán đúng và sai.

Random Forest Tuned có mức confidence trung bình thấp hơn đối với các mẫu dự đoán sai. Tuy nhiên, mô hình vẫn tồn tại những trường hợp dự đoán sai với confidence cao.

Các xác suất dự đoán chưa được hiệu chỉnh nên không được xem là mức đảm bảo chính xác của kết quả phân loại.

![Confidence Distribution](figures/43_error_confidence_boxplot.png)

## 9. Hạn chế

- Thực nghiệm chỉ sử dụng tập Validation.
- Các vùng đặc trưng khó phân loại được xác định chủ yếu bằng thống kê mô tả và trực quan hóa.
- Chưa thực hiện kiểm định thống kê để xác định mức độ khác biệt giữa các nhóm.
- Chưa kiểm chứng chất lượng nhãn của những mẫu bị tất cả mô hình phân loại sai.
- Xác suất dự đoán chưa được calibration.
- Các kết quả chưa chứng minh quan hệ nhân quả giữa từng đặc trưng và lỗi phân loại.

## 10. Kết luận

Kết quả phân tích cho thấy nhiều lỗi phân loại xuất hiện ở những mẫu có đặc trưng hình thái tương đồng giữa hai giống gạo.

Các mẫu Cammeo có kích thước nhỏ hơn và các mẫu Osmancik có kích thước lớn hơn so với nhóm dự đoán đúng thường xuất hiện trong nhóm bị phân loại sai.

Random Forest Original có tỷ lệ lỗi thấp nhất trên Validation, trong khi Random Forest Tuned giảm đáng kể độ phức tạp và khoảng cách giữa kết quả huấn luyện và đánh giá.

Decision Tree có ưu điểm về cấu trúc đơn giản, tốc độ huấn luyện và khả năng giải thích.

Kết quả Error Analysis được sử dụng kết hợp với Validation, Cross-Validation và độ phức tạp mô hình để lựa chọn mô hình cuối cùng trước khi đánh giá trên tập Test.