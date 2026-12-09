# Ví dụ cho ba mode

Ví dụ minh hoạ output. Không dùng nguyên văn làm câu trả lời; áp dụng quy trình vào văn bản thật.

## 1. Mode soát — mở bài tiểu luận

**Bản gốc:**

> Trong bối cảnh chuyển đổi số đang diễn ra mạnh mẽ, việc ứng dụng trí tuệ nhân tạo trong giáo dục không chỉ giúp nâng cao hiệu quả giảng dạy mà còn mở ra nhiều cơ hội học tập mới. Điều này cho thấy tầm quan trọng của việc đổi mới phương pháp dạy học. Đó chính là chìa khóa để nâng cao chất lượng đào tạo.

**Output:**

```markdown
## Tổng quan

- Loại văn bản: mở bài tiểu luận
- Số mẫu phát hiện: 6 (Chắc chắn 4 / Nên sửa 2 / Cân nhắc 0)
- Rủi ro fact: không có số liệu, không có trích dẫn

## Bảng soát

| # | Vị trí | Mẫu | Mức | Gợi ý |
|---|---|---|---|---|
| 1 | Đoạn 1, câu 1 | "Trong bối cảnh... mạnh mẽ" | Nên sửa | Bỏ, hoặc thay bằng một mốc/sự kiện cụ thể dẫn tới vấn đề |
| 2 | Đoạn 1, câu 1 | "không chỉ... mà còn" | Chắc chắn | Nêu thẳng một tác động chính, bỏ vế phủ định |
| 3 | Đoạn 1, câu 1 | "mở ra nhiều cơ hội" | Nên sửa | Nêu cơ hội cụ thể, hoặc bỏ nếu không có bằng chứng |
| 4 | Đoạn 1, câu 2 | "Điều này cho thấy tầm quan trọng" | Chắc chắn | Bỏ câu chốt, thay bằng hệ quả hoặc ví dụ |
| 5 | Đoạn 1, câu 3 | "Đó chính là chìa khóa" | Chắc chắn | Bỏ ẩn dụ, nêu kết luận trực tiếp nếu có |
| 6 | Cả đoạn | Ba câu chốt liên tiếp | Chắc chắn | Gộp thành 2 câu, mỗi câu một ý có fact |

## Cần kiểm lại

- Không phát hiện thay đổi fact.

## Bước tiếp

Muốn mình sửa nhẹ hay viết lại mạnh không?
```

**Ghi chú:** không tự thêm ví dụ "trường X dùng AI chấm bài" vì bản gốc không có.

## 2. Mode sửa nhẹ — đoạn báo cáo có trích dẫn

**Bản gốc:**

> Theo Nguyễn và Trần (2024), việc áp dụng học sâu trong phát hiện nội dung không phù hợp đã đạt được những kết quả đáng khích lệ. Mô hình đạt độ chính xác 87,4% trên tập kiểm thử, được đánh giá là vượt trội so với các phương pháp truyền thống.

**Bản sửa:**

> Theo Nguyễn và Trần (2024), các mô hình học sâu phát hiện nội dung không phù hợp đạt độ chính xác 87,4% trên tập kiểm thử, cao hơn các phương pháp truyền thống trong cùng nghiên cứu.

**Bảng thay đổi:**

| Vị trí | Trước | Sau | Lý do |
|---|---|---|---|
| Câu 1 | "việc áp dụng học sâu... đã đạt được những kết quả đáng khích lệ" | "các mô hình học sâu... đạt độ chính xác 87,4%" | Bỏ đánh giá chung, dùng số liệu đã có |
| Câu 2 | "được đánh giá là vượt trội" | "cao hơn... trong cùng nghiên cứu" | Nêu phạm vi so sánh, tránh mượn uy tín |

**Cần kiểm lại:**

| # | Vị trí | Fact | Trạng thái | Ghi chú |
|---|---|---|---|---|
| 1 | Câu 1 | Nguyễn và Trần (2024) | Nguyên vẹn | |
| 2 | Câu 2 | 87,4% | Nguyên vẹn | |
| 3 | Câu 2 | "vượt trội" | Đã đổi | Thành "cao hơn"; cần xác nhận mức chênh lệch nếu muốn nêu số |

## 3. Mode viết lại mạnh — đoạn kết tiểu luận

**Bản gốc:**

> Nhìn chung, có thể thấy rằng việc nghiên cứu và phát triển các phương pháp phát hiện nội dung không phù hợp là vô cùng cần thiết. Điều này không chỉ bảo vệ trẻ em mà còn góp phần xây dựng một môi trường số an toàn hơn. Đó là trách nhiệm của tất cả chúng ta.

**Bản viết lại:**

> Nghiên cứu trong ba bài báo cho thấy hai hướng chính: phân loại đa phương thức và tiền huấn luyện tự giám sát. Cả hai đều cần dữ liệu gán nhãn chất lượng cao, trong khi dữ liệu loại này còn thiếu. Vì vậy, bước tiếp theo là xây dựng bộ dữ liệu có kiểm chứng thay vì chỉ tối ưu mô hình.

**Tóm tắt thay đổi:**

- Bỏ "Nhìn chung", "có thể thấy rằng", "vô cùng cần thiết".
- Thay khẩu hiệu bằng hai hướng nghiên cứu cụ thể.
- Bỏ câu kết kêu gọi, thay bằng hướng tiếp theo.

**Cần kiểm lại:**

- "ba bài báo" phải khớp số bài thực tế trong bài.
- Hai hướng nghiên cứu phải đúng với nội dung đã đọc.

## 4. Mode soát — README có code block

**Bản gốc:**

````markdown
## Tính năng

**Nhanh chóng:** Hệ thống xử lý video trong thời gian thực.
**Chính xác:** Đạt độ chính xác cao trên nhiều bộ dữ liệu.
**Dễ dùng:** Chỉ cần một lệnh để chạy.

## Cài đặt

```bash
pip install -r requirements.txt
python train.py --config configs/base.yaml
```
````

**Output:**

```markdown
## Tổng quan

- Loại văn bản: README
- Số mẫu phát hiện: 4 (Chắc chắn 1 / Nên sửa 3 / Cân nhắc 0)
- Rủi ro fact: ba tuyên bố định lượng chưa có số

## Bảng soát

| # | Vị trí | Mẫu | Mức | Gợi ý |
|---|---|---|---|---|
| 1 | Tính năng | Bold làm nhãn | Chắc chắn | Đổi thành bullet thường |
| 2 | Tính năng | "trong thời gian thực" | Nên sửa | Nêu FPS hoặc độ trễ đo được |
| 3 | Tính năng | "độ chính xác cao trên nhiều bộ dữ liệu" | Nên sửa | Nêu metric và dataset cụ thể |
| 4 | Tính năng | "Chỉ cần một lệnh để chạy" | Nên sửa | Giữ nếu đúng; nếu cần cài dependencies thì ghi rõ |

## Cần kiểm lại

- Không đụng khối code trong mục Cài đặt.

## Bước tiếp

Muốn mình sửa nhẹ phần mô tả không?
```

**Ghi chú:** code fence, `pip install`, `python train.py` và path `configs/base.yaml` giữ nguyên.

## 5. Mode sửa nhẹ — tóm tắt paper

**Bản gốc:**

> Bài báo giới thiệu VideoMAE, một phương pháp tiền huấn luyện tự giám sát cho video. Phương pháp này đạt kết quả tốt trên Kinetics-400 và các bộ dữ liệu khác. Tuy nhiên, phương pháp vẫn còn một số hạn chế nhất định.

**Bản sửa:**

> Bài báo giới thiệu VideoMAE, phương pháp tiền huấn luyện tự giám sát cho video. Trên Kinetics-400, mô hình đạt kết quả cao hơn các baseline được so sánh. Bài báo chưa phân tích chi phí tính toán khi mở rộng quy mô.

**Bảng thay đổi:**

| Vị trí | Trước | Sau | Lý do |
|---|---|---|---|
| Câu 2 | "đạt kết quả tốt trên... và các bộ dữ liệu khác" | "đạt kết quả cao hơn các baseline được so sánh" | Bỏ "tốt" chung chung; nêu phạm vi so sánh |
| Câu 3 | "một số hạn chế nhất định" | "chưa phân tích chi phí tính toán" | Nêu hạn chế cụ thể |

**Cần kiểm lại:**

| # | Vị trí | Fact | Trạng thái | Ghi chú |
|---|---|---|---|---|
| 1 | Câu 1 | VideoMAE | Nguyên vẹn | Giữ tên gốc |
| 2 | Câu 2 | Kinetics-400 | Nguyên vẹn | Giữ tên dataset |
| 3 | Câu 3 | "chưa phân tích chi phí tính toán" | Cần xác nhận | Phải đúng với nội dung bài báo; nếu không, giữ câu gốc |
