# BÁO CÁO ĐỒ ÁN
## Hệ thống gợi ý phim tuần tự bằng Deep Learning

**Học phần:** Deep Learning  
**Đề tài:** Movie Recommendation System  
**Mô hình thực nghiệm:** RNN, LSTM, GRU  
**Datasets:** MovieLens 1M và MovieLens 100K

---

# MỤC LỤC
1. Giới thiệu  
2. Kiến trúc hệ thống  
3. Dữ liệu và tiền xử lý  
4. Kiến trúc mô hình  
5. Huấn luyện mô hình  
6. Kết quả thử nghiệm, so sánh, đánh giá  

---

# 1. Giới thiệu

### 1.1 Bài toán
Đề tài xây dựng một hệ thống gợi ý phim theo hướng **sequential recommendation**: từ lịch sử xem phim theo thời gian của người dùng, mô hình dự đoán phim kế tiếp mà người dùng có khả năng xem.

Khác với bài toán dự đoán rating, hệ thống này chỉ coi mỗi tương tác của người dùng là một tín hiệu ngầm (implicit feedback) và học quan hệ tuần tự giữa các phim đã xem.

### 1.2 Mục tiêu
- Dự đoán phim tiếp theo từ chuỗi lịch sử xem.
- So sánh các kiến trúc hồi tiếp: RNN, LSTM, GRU.
- So sánh các bộ tối ưu: SGD và Adam.
- Đánh giá bằng các chỉ số Top-1 Accuracy và Hit Ratio @10.
- Tạo notebook demo cho phép nhập lịch sử xem và gợi ý phim.

### 1.3 Phạm vi thực nghiệm
Dự án hiện thực hóa pipeline đầy đủ gồm:
- tải và tiền xử lý dữ liệu,
- huấn luyện mô hình,
- đánh giá trên tập test,
- so sánh kết quả giữa các kiến trúc và bộ tối ưu,
- trực quan hóa loss và metric,
- demo gợi ý phim tương tác.

---

# 2. Kiến trúc hệ thống

### 2.1 Tổng quan
Hệ thống được thiết kế theo pipeline tuần tự, gồm các khối chính:

1. **Tải dữ liệu** từ MovieLens.
2. **Tiền xử lý** theo từng người dùng và tách train/validation/test theo thời gian.
3. **Tạo chuỗi đầu vào** bằng sliding window.
4. **Huấn luyện mô hình** theo từng kiến trúc và bộ tối ưu.
5. **Đánh giá** trên tập test.
6. **Tổng hợp kết quả** và trực quan hóa.
7. **Demo gợi ý** với đầu vào là tên phim.

### 2.2 Luồng xử lý
- Dữ liệu ratings được đọc từ thư mục data.
- Mỗi người dùng được sắp xếp theo timestamp để bảo toàn thứ tự thời gian.
- Chuỗi được chia theo tỷ lệ 80/10/10 cho train/val/test.
- Mỗi phần dữ liệu lại được tạo sample độc lập để tránh rò rỉ thông tin.
- Mô hình nhận vào user id, chuỗi phim đã xem và độ dài thực của chuỗi.
- Đầu ra là logits trên toàn bộ không gian phim.

### 2.3 Vấn đề hệ thống giải quyết
Hệ thống giải quyết bài toán:
- dự đoán item kế tiếp trong chuỗi tương tác,
- khai thác đồng thời đặc trưng người dùng và ngữ cảnh lịch sử xem,
- xử lý chuỗi có độ dài thay đổi bằng packed sequence,
- tối ưu để có thể chạy trên GPU khi sẵn sàng.

### 2.4 Sơ đồ kiến trúc tổng quát
Có thể minh họa theo sơ đồ sau trong báo cáo chính thức:

```text
Ratings theo thời gian
      ↓
Chia theo từng user (80/10/10)
      ↓
Tạo sequence (input, target)
      ↓
Pad sequence + batch
      ↓
User embedding + Movie embedding
      ↓
RNN / LSTM / GRU
      ↓
Fully-connected layer
      ↓
Logits dự đoán phim tiếp theo
      ↓
Đánh giá Top-1 và HR@10
```

---

# 3. Dữ liệu và tiền xử lý

## 3.1 Các tập dữ liệu sử dụng cho thực nghiệm mô hình

### 3.1.1 MovieLens 1M
- Là tập dữ liệu chính trong pipeline mặc định.
- Gồm các cột: `user_id`, `movie_id`, `rating`, `timestamp`.
- Được dùng cho huấn luyện, đánh giá và demo chính.

### 3.1.2 MovieLens 100K
- Được dùng để so sánh kết quả với ML-1M trong phần tổng hợp.
- Hỗ trợ kiểm tra mức ổn định của mô hình trên tập dữ liệu nhỏ hơn.

### 3.1.3 Thành phần metadata
Ngoài ratings, hệ thống còn đọc metadata phim như tiêu đề và thể loại để phục vụ ánh xạ tên phim trong phần demo.

## 3.2 Tiền xử lý dữ liệu

### 3.2.1 Sắp xếp theo thời gian
Với mỗi người dùng, toàn bộ lượt xem được sắp xếp tăng dần theo `timestamp` để đảm bảo tính tuần tự.

### 3.2.2 Chia train/validation/test theo từng người dùng
Thay vì chia ngẫu nhiên, mỗi user được chia theo thứ tự thời gian:
- 80% đầu: train
- 10% tiếp theo: validation
- 10% cuối: test

Cách chia này giúp mô hình học trên lịch sử quá khứ và đánh giá trên tương lai gần, phù hợp với bài toán gợi ý tuần tự.

### 3.2.3 Tạo sample bằng sliding window
Từ từng đoạn dữ liệu của user, các mẫu được tạo theo dạng:
- Input: một chuỗi phim đã xem,
- Target: phim tiếp theo.

Độ dài chuỗi đầu vào tối đa là 50. Nếu chuỗi dài hơn, dữ liệu phía trái được cắt bỏ.

### 3.2.4 Ánh xạ chỉ mục
- User id được ánh xạ sang chỉ số liên tục bắt đầu từ 0.
- Movie id được ánh xạ sang chỉ số liên tục và dành riêng index 0 cho padding.

### 3.2.5 Padding và batching
- Các sequence có độ dài khác nhau được padding bên phải.
- `sequence_lengths` được giữ lại để xử lý packed sequence trong mô hình.
- Batch trả về gồm: user ids, padded sequences, sequence lengths, targets.

### 3.2.6 Bảo vệ khỏi rò rỉ dữ liệu
Train, validation và test được xây dựng độc lập trong từng split, không có sample nào đi xuyên qua ranh giới split. Điều này giúp đánh giá phản ánh đúng năng lực dự đoán tương lai.

---

# 4. Kiến trúc mô hình

## 4.1 Giới thiệu kiến trúc mô hình
Mô hình chính là một biến thể của mạng hồi tiếp tuần tự với lớp embedding cho người dùng và phim, sau đó nối hai biểu diễn lại và đưa vào backbone hồi tiếp.

Tên lớp trong mã nguồn là `SequenceRecommender`.

## 4.2 Mô hình sử dụng
Mô hình hỗ trợ ba backbone:
- RNN
- LSTM
- GRU

Trong thực nghiệm, cả ba kiến trúc được so sánh trên cùng quy trình huấn luyện và đánh giá.

## 4.3 Số lớp và thành phần chính
Kiến trúc mô hình gồm các phần:
- User embedding
- Movie embedding
- Lớp dropout
- Recurrent layer
- Fully-connected output layer

### 4.3.1 Embedding
- User embedding: ánh xạ user id thành vector đặc trưng.
- Movie embedding: ánh xạ movie id thành vector đặc trưng, có padding index 0.

### 4.3.2 Ghép đặc trưng user và movie
Tại mỗi timestep, vector embedding của user được lặp theo chiều thời gian và ghép với embedding của movie tương ứng.

### 4.3.3 Xử lý chuỗi thay đổi độ dài
Mô hình sử dụng packed sequence để tránh học trên phần padding:
- `pack_padded_sequence(..., enforce_sorted=False)`
- `pad_packed_sequence(...)`

### 4.3.4 Lấy hidden state cuối thực
Mô hình không lấy timestep cuối của tensor đã pad, mà lấy trạng thái ẩn tại timestep thật cuối cùng dựa trên `sequence_lengths`.

### 4.3.5 Output
Lớp cuối là một fully-connected layer với đầu ra có kích thước bằng số phim. Mô hình trả về logits thô để dùng trực tiếp với `CrossEntropyLoss`.

### 4.3.6 Hàm predict
Hàm `predict(...)` dùng softmax trên logits để tạo xác suất phục vụ suy luận và lấy top-k.

## 4.4 Input / Output
- **Input:** user id, chuỗi phim đã xem, độ dài chuỗi.
- **Output:** logits trên toàn bộ tập phim, sau đó chuyển sang xác suất để suy luận.

## 4.5 Bảng tóm tắt kiến trúc

| Thành phần | Mô tả |
|---|---|
| User Embedding | Biểu diễn người dùng bằng vector học được |
| Movie Embedding | Biểu diễn phim bằng vector học được |
| Fusion | Ghép embedding user với embedding movie theo từng timestep |
| Recurrent Backbone | RNN / LSTM / GRU |
| Dropout | Giảm overfitting |
| Output Layer | Linear layer ra số lớp bằng số phim |

---

# 5. Huấn luyện mô hình

## 5.1 Siêu tham số trong mô hình
Một cấu hình điển hình trong code:
- user embedding dimension: 32
- movie embedding dimension: 64
- hidden dimension: 128
- số layer recurrent: 1
- dropout: 0.3
- max sequence length: 50
- batch size khởi tạo: 256

## 5.2 Hàm mất mát và tối ưu
- Hàm mất mát: `CrossEntropyLoss`
- Dữ liệu đầu vào loss là logits thô, không áp dụng softmax trước khi tính loss.
- Optimizer được so sánh: SGD và Adam.

## 5.3 Quá trình train, optimization, fine-tuning
Pipeline huấn luyện bao gồm:
1. Khởi tạo mô hình theo kiến trúc cần kiểm tra.
2. Chạy train loop trên tập train.
3. Đánh giá loss trên tập validation sau mỗi epoch.
4. Lưu train loss và val loss theo epoch.
5. Đánh giá trên test để lấy Top-1 và HR@10.

### 5.3.1 Cơ chế xử lý OOM
Nếu GPU gặp lỗi out-of-memory, batch size được tự động giảm một nửa theo chuỗi:
256 → 128 → 64 → ...

Cách này giúp quá trình thực nghiệm vẫn tiếp tục mà không cần chỉnh tay quá nhiều.

### 5.3.2 Tuning learning rate
Các giá trị learning rate được thử nghiệm:
- 1e-2
- 1e-3
- 1e-4

## 5.4 Trình bày dạng bảng ngắn gọn

| Nhóm thực nghiệm | Giá trị thử |
|---|---|
| Backbone | RNN, LSTM, GRU |
| Optimizer | SGD, Adam |
| Learning rate | 1e-2, 1e-3, 1e-4 |
| Max sequence length | 50 |
| Batch size khởi tạo | 256 |
| Loss | CrossEntropyLoss |

---

# 6. Kết quả thử nghiệm, so sánh, đánh giá

## 6.1 Chỉ số đánh giá
Hệ thống đánh giá bằng hai metric chính:
- **Top-1 Accuracy**: tỷ lệ dự đoán đúng phim đứng đầu.
- **Hit Ratio @10**: tỷ lệ target xuất hiện trong top-10 dự đoán.

## 6.2 So sánh kiến trúc mô hình
Kết quả từ file tổng hợp `architecture_metrics_comparison.csv`:

![](exports/comparison_ml100k_vs_ml1m/architecture_comparison.png)

| Dataset | Architecture | Top-1 | HR@10 |
|---|---:|---:|---:|
| ML-1M | RNN | 0.023594 | 0.129364 |
| ML-1M | LSTM | 0.020896 | 0.114972 |
| ML-1M | GRU | 0.023067 | 0.117857 |
| ML-100K | RNN | 0.004514 | 0.020517 |
| ML-100K | LSTM | 0.002770 | 0.018978 |
| ML-100K | GRU | 0.003488 | 0.020927 |

### Nhận xét
- Trên ML-1M, RNN cho HR@10 cao nhất trong nhóm kiến trúc thử nghiệm.
- Trên ML-100K, GRU nhỉnh hơn nhẹ về HR@10, còn RNN có Top-1 cao hơn một chút.
- Chênh lệch giữa các backbone không quá lớn, cho thấy chất lượng biểu diễn phụ thuộc mạnh vào dữ liệu và cấu hình huấn luyện.

## 6.3 So sánh optimizer và learning rate
Kết quả từ file `optimizer_metrics_comparison.csv`:

![](exports/comparison_ml100k_vs_ml1m/optimizer_comparison.png)

| Dataset | Optimizer | LR | Top-1 | HR@10 |
|---|---|---:|---:|---:|
| ML-1M | SGD | 0.01 | 0.001789 | 0.014465 |
| ML-1M | SGD | 0.001 | 0.001055 | 0.008520 |
| ML-1M | SGD | 0.0001 | 0.000331 | 0.002885 |
| ML-1M | Adam | 0.01 | 0.003732 | 0.020761 |
| ML-1M | Adam | 0.001 | 0.023025 | 0.123595 |
| ML-1M | Adam | 0.0001 | 0.012945 | 0.073098 |
| ML-100K | SGD | 0.01 | 0.000000 | 0.002052 |
| ML-100K | SGD | 0.001 | 0.000000 | 0.000718 |
| ML-100K | SGD | 0.0001 | 0.000000 | 0.001231 |
| ML-100K | Adam | 0.01 | 0.003283 | 0.023082 |
| ML-100K | Adam | 0.001 | 0.002565 | 0.019491 |
| ML-100K | Adam | 0.0001 | 0.000923 | 0.008309 |

### Nhận xét
- Adam vượt trội hơn SGD trên cả hai dataset.
- Learning rate 1e-3 là cấu hình tốt nhất trong các thử nghiệm với Adam trên ML-1M.
- Với SGD, kết quả nhìn chung thấp và ít ổn định hơn.

## 6.4 Kết quả tốt nhất theo từng giai đoạn
Kết quả tổng hợp từ `best_summary_comparison.csv`:

![](exports/comparison_ml100k_vs_ml1m/best_summary_comparison.png)

| Giai đoạn | Top-1 ML-100K | Top-1 ML-1M | HR@10 ML-100K | HR@10 ML-1M |
|---|---:|---:|---:|---:|
| Sau train (best architecture) | 0.003488 | 0.023594 | 0.020927 | 0.129364 |
| Sau optimize (best optimizer) | 0.003283 | 0.023025 | 0.023082 | 0.123595 |

### Kết luận từ bảng tổng hợp
- Kiến trúc tốt nhất theo HR@10 trên ML-1M là RNN trong bộ thử nghiệm hiện tại.
- Cấu hình optimizer tốt nhất là Adam với learning rate 1e-3.
- Việc tinh chỉnh optimizer giúp cải thiện rõ rệt hơn so với thay đổi backbone trong một số trường hợp.

## 6.5 Biểu đồ cần chèn vào báo cáo
Các hình đã được xuất sẵn trong thư mục exports:
- ![](exports/comparison_ml100k_vs_ml1m/architecture_comparison.png)
- ![](exports/comparison_ml100k_vs_ml1m/optimizer_comparison.png)
- ![](exports/comparison_ml100k_vs_ml1m/best_summary_comparison.png)
- ![](exports/comparison_ml100k_vs_ml1m/arch_loss_curves.png)
- ![](exports/comparison_ml100k_vs_ml1m/opt_loss_curves.png)

Nếu làm báo cáo Word/PDF, có thể chèn các ảnh này vào đúng vị trí tương ứng để minh họa đường loss và so sánh metric.

## 6.6 Đánh giá tổng quan
Hệ thống đã đáp ứng các mục tiêu chính:
- xử lý dữ liệu tuần tự theo từng user,
- tránh leakage giữa các split,
- hỗ trợ nhiều backbone recurrent,
- đánh giá bằng các metric phù hợp cho recommendation,
- có khả năng mở rộng để demo gợi ý tương tác.

---


