# Quy ước văn bản học tập tiếng Việt

Áp dụng sau lượt 1 (AI tells). File này quy định cách viết cho từng loại tài liệu, không thay thế yêu cầu của giảng viên.

## Nguyên tắc chung

- Kết luận trước, giải thích sau. Đoạn mở nêu vấn đề và mục tiêu, không dẫn dắt.
- Một đoạn một ý. Câu dài ngắn xen kẽ, không đều nhịp.
- Động từ cụ thể thay cho cụm danh từ: "phân tích" thay cho "việc thực hiện phân tích".
- Chỉ dùng từ chắc chắn khi có bằng chứng. Còn lại dùng "có thể", "gợi ý", "trong phạm vi dữ liệu".
- Không viết câu chỉ để nối đoạn. Bỏ "Ngoài ra", "Hơn nữa", "Bên cạnh đó" nếu không có quan hệ thật.

## Tiểu luận, báo cáo môn

### Mở bài

Nêu ba thứ, không hơn:

1. Vấn đề hoặc hiện tượng cần giải thích.
2. Mục tiêu của bài.
3. Phạm vi: dữ liệu nào, giới hạn nào.

Tránh mở bằng bối cảnh chung ("Trong bối cảnh...", "Với sự phát triển...") nếu câu đó không dẫn tới mục tiêu.

### Thân bài

Mỗi mục theo thứ tự:

1. Khẳng định hoặc câu hỏi.
2. Bằng chứng: số liệu, ví dụ, nguồn.
3. Diễn giải: bằng chứng đó nghĩa là gì.
4. Giới hạn hoặc phản biện ngắn, nếu có.

Không dùng bullet cho lập luận. Bullet chỉ dành cho danh sách thật như tiêu chí, bước, thành phần.

### Kết bài

- Trả lời đúng mục tiêu đã nêu ở mở bài.
- Nêu hạn chế của bài.
- Nêu hướng tiếp theo, ngắn.

Không thêm ý mới ở kết bài. Không dùng "Tóm lại" để nhắc lại nguyên đoạn.

### Xưng hô

Chọn một cách và giữ đến hết bài:

- "Bài viết này" cho báo cáo môn.
- "Tác giả" cho tiểu luận trang trọng.
- "Chúng tôi" khi có nhóm hoặc khi mô tả nghiên cứu.

Không đổi giữa "tôi", "chúng ta", "tác giả" trong cùng một bài.

## Tóm tắt, ghi chú paper

### Cấu trúc

1. Bài giải quyết vấn đề gì.
2. Phương pháp chính, một đến hai câu.
3. Dữ liệu: tên dataset, quy mô, cách chia.
4. Kết quả: metric, con số, so sánh với baseline.
5. Hạn chế hoặc điều kiện áp dụng.
6. Nhận xét của người đọc, tách riêng khỏi phần tóm tắt.

### Quy tắc

- Giữ tên phương pháp, dataset, metric: `VideoMAE`, `Kinetics-400`, `mAP`, `top-1 accuracy`.
- Không Việt hoá thuật ngữ. Lần đầu có thể thêm ngoặc: "học tự giám sát (self-supervised learning)".
- Phân biệt rõ câu của tác giả và nhận xét của bạn. Đánh dấu nhận xét bằng "Theo tôi", "Điểm đáng chú ý", hoặc để ở mục riêng.
- Không suy ra kết quả ngoài phạm vi bài báo.
- Nếu bài không nêu, ghi "không nêu", không đoán.

### Ví dụ câu kết quả

> Trên Kinetics-400, VideoMAE đạt 81,5% top-1 với ít dữ liệu huấn luyện hơn các baseline được so sánh.

Giữ nguyên tên dataset, metric, con số. Không đổi thành "hiệu suất rất cao".

## README

### Cấu trúc

1. Tên project, một câu mô tả.
2. Tính năng chính, 3–5 gạch đầu dòng.
3. Yêu cầu môi trường.
4. Cài đặt, lệnh copy được.
5. Ví dụ chạy nhanh.
6. Cấu trúc thư mục, nếu cần.
7. License, dẫn link thay vì chép toàn văn.

### Quy tắc

- Không viết như trang bán hàng. Bỏ "mạnh mẽ", "đột phá", "tối ưu vượt trội".
- Code fence, command, path, tên biến, bảng cấu hình: giữ nguyên từng ký tự.
- Heading mô tả nội dung, không dùng khẩu hiệu.
- Không bold từng dòng. Chỉ bold cảnh báo hoặc thuật ngữ mới.
- Ví dụ phải chạy được. Nếu chưa kiểm chứng, ghi rõ.

### Khi soát README

Chỉ soát phần prose: mô tả, tính năng, hướng dẫn. Không sửa:

- Khối code.
- Lệnh terminal.
- Đường dẫn file.
- Bảng biến môi trường.
- Badge và link.

## Trích dẫn APA và IEEE

### APA

- Trong bài: (Nguyễn, 2024) hoặc Nguyễn (2024).
- Nhiều tác giả: (Nguyễn & Trần, 2024); từ ba tác giả: (Nguyễn và cộng sự, 2024).
- Danh mục: Tác giả. (Năm). *Tên bài*. Tạp chí, tập(số), trang. DOI/URL.
- Giữ nguyên thứ tự tác giả, năm, DOI.

### IEEE

- Trong bài: [1], [2], [1], [3].
- Đánh số theo thứ tự xuất hiện.
- Danh mục: [1] T. Tác giả, "Tên bài," *Tạp chí*, vol. x, no. y, pp. z–w, Năm.

### Được sửa và không được sửa

| Được sửa | Không được sửa |
|---|---|
| Câu dẫn trước citation | Năm, tên tác giả, số trang, DOI |
| Cách diễn đạt ý | Thứ tự tác giả |
| Vị trí citation trong câu, nếu nghĩa không đổi | Nội dung trong ngoặc của citation |
| Câu giải thích thêm của bạn | Danh mục tham khảo |

Nếu nghi ngờ, để nguyên và ghi vào "Cần kiểm lại".

## Thuật ngữ

- Giữ dạng gốc: `transformer`, `self-supervised`, `fine-tuning`, `weak supervision`, `attention`.
- Lần đầu có thể kèm giải thích ngắn trong ngoặc. Các lần sau dùng một dạng duy nhất.
- Không đổi cách gọi giữa các mục. Nếu đã dùng "học tự giám sát" thì không chuyển sang "tự học có giám sát".
- Tên riêng, tên bài báo, tên dataset: giữ nguyên chính tả gốc.

## Định dạng

- Heading phân cấp: `#` cho tiêu đề bài, `##` cho mục lớn, `###` cho mục con. Không nhảy cấp.
- Bullet khi liệt kê. Đoạn văn khi lập luận.
- Bảng khi so sánh từ ba cột trở lên.
- Công thức trong `$...$` hoặc khối riêng, giữ nguyên ký hiệu.
- Số liệu dùng dấu phẩy thập phân theo quy ước tài liệu; giữ nhất quán.

## Câu nên tránh

| Câu | Vấn đề | Thay bằng |
|---|---|---|
| "Trong bối cảnh..." | bối cảnh chung, không dẫn tới mục tiêu | mốc thời gian hoặc sự kiện cụ thể |
| "Đóng vai trò quan trọng" | không đo được | số liệu hoặc bỏ |
| "Không chỉ... mà còn" | tương phản rỗng | nêu thẳng ý chính |
| "Nhìn chung / Tóm lại" | nhắc lại | bỏ hoặc nêu kết luận mới |
| "Có thể thấy rằng" | thừa | bỏ |
| "Một cách hiệu quả" | chung chung | nêu chỉ số |
| "Các nghiên cứu đã chỉ ra" | thiếu nguồn | thêm citation |
| "Được đánh giá là" | thiếu chủ thể | nêu ai đánh giá |
| "Trong phần này, tác giả sẽ" | viết về bài viết | vào nội dung |
| "Dưới đây là" | tàn dư chatbot | bỏ |

## Checklist theo loại

### Tiểu luận, báo cáo

- [ ] Mở bài nêu vấn đề, mục tiêu, phạm vi.
- [ ] Mỗi đoạn có một ý chính.
- [ ] Kết bài trả lời mục tiêu.
- [ ] Xưng hô nhất quán.
- [ ] Citation APA/IEEE đúng và đủ.

### Tóm tắt paper

- [ ] Đủ 5 phần: vấn đề, phương pháp, dữ liệu, kết quả, hạn chế.
- [ ] Metric và dataset giữ nguyên.
- [ ] Nhận xét tách khỏi tóm tắt.
- [ ] Không suy diễn ngoài bài.

### README

- [ ] Mô tả ngắn, không marketing.
- [ ] Lệnh cài đặt và ví dụ chạy được.
- [ ] Code, path, bảng cấu hình không bị sửa.
- [ ] Heading mô tả nội dung.
