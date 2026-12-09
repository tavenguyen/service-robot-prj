# Bảo toàn fact và định dạng

Chạy ở lượt 2, sau khi đã đánh dấu AI tells. Áp dụng cho cả ba mode; ở mode soát chỉ báo, không sửa.

## Mục tiêu

Không làm mất, đổi hoặc thêm bất kỳ thông tin nào khi sửa văn phong. Một câu sửa đẹp nhưng sai số liệu là lỗi nặng hơn câu gốc.

## Quy trình

### Bước 1 — Trích fact

Đọc bản gốc, lập bảng:

| # | Vị trí | Fact | Giá trị gốc |
|---|---|---|---|
| 1 | Đoạn 2 | Tỷ lệ | 37% |
| 2 | Đoạn 3 | Năm công bố | 2023 |
| 3 | Đoạn 4 | Dataset | Kinetics-400 |

Chỉ ghi fact, không ghi nhận xét.

### Bước 2 — So khớp

Sau khi có bản sửa, đối chiếu từng dòng. Trạng thái:

- `Nguyên vẹn`: giữ đúng giá trị và ý nghĩa.
- `Đã đổi`: khác giá trị, đơn vị, phạm vi hoặc mức độ chắc chắn.
- `Mất`: không còn trong bản sửa.
- `Không xác định`: bản gốc mơ hồ, không kết luận được.

### Bước 3 — Báo cáo

Thêm mục này vào output:

```markdown
## Cần kiểm lại

| # | Vị trí | Fact | Trạng thái | Ghi chú |
|---|---|---|---|---|
| 1 | Đoạn 2 | Tỷ lệ 37% | Nguyên vẹn | |
| 2 | Đoạn 3 | Năm 2023 | Đã đổi | Bản sửa ghi 2024 |
```

Nếu không có vấn đề, ghi: "Không phát hiện thay đổi fact."

## Checklist fact

### Số liệu

- [ ] Con số giữ nguyên: 37% không thành "hơn 30%", "gần 40%".
- [ ] Đơn vị giữ nguyên: %, điểm phần trăm, giây, GB, nghìn/triệu.
- [ ] Khoảng tin cậy, độ lệch chuẩn, giá trị p giữ nguyên.
- [ ] Số thứ tự bảng/hình giữ nguyên.

### Thời gian

- [ ] Ngày, tháng, năm giữ nguyên.
- [ ] Khoảng thời gian giữ nguyên: "2019–2023" không thành "từ 2019".
- [ ] Mốc "hiện tại" được thay bằng năm cụ thể nếu bản gốc có.

### Tên và định danh

- [ ] Tên tác giả, tên bài, tên hội nghị/tạp chí.
- [ ] Tên phương pháp, model, dataset, metric.
- [ ] Viết tắt và dạng đầy đủ khớp nhau.
- [ ] Tên riêng giữ nguyên chính tả, dấu.

### Trích dẫn

- [ ] Citation trong bài còn đúng vị trí và đúng nguồn.
- [ ] Năm trong citation khớp danh mục.
- [ ] Số thứ tự IEEE không đổi.
- [ ] DOI, URL, số trang, volume, issue giữ nguyên.
- [ ] Không thêm citation mới.

### Quote

- [ ] Trích dẫn nguyên văn nằm trong ngoặc kép, giữ từng từ.
- [ ] Không rút gọn quote mà không đánh dấu `[...]`.
- [ ] Không dịch quote nếu bản gốc là tiếng Anh, trừ khi có ghi chú.

### Logic và phạm vi

- [ ] Phủ định còn nguyên: "không", "chưa", "không thể".
- [ ] Định lượng còn nguyên: "tất cả", "phần lớn", "một số", "vài".
- [ ] Mức chắc chắn còn nguyên: "có thể" không thành "sẽ", "gợi ý" không thành "chứng minh".
- [ ] Nhân quả không bị nâng cấp: "liên quan" không thành "gây ra".
- [ ] So sánh không bị đổi chiều: "cao hơn" không thành "thấp hơn", "gấp đôi" không thành "tăng gấp ba".
- [ ] Điều kiện và giới hạn còn nguyên: "trong điều kiện X", "trên tập kiểm thử".

### Định nghĩa

- [ ] Định nghĩa thuật ngữ không bị đổi nghĩa.
- [ ] Ký hiệu công thức giữ nguyên.
- [ ] Chỉ số dưới, chỉ số trên, chữ Hy Lạp giữ nguyên.

## Checklist định dạng

- [ ] Heading giữ cấp và thứ tự.
- [ ] Danh sách giữ số mục và thứ tự.
- [ ] Code fence giữ nguyên nội dung, ngôn ngữ và vị trí.
- [ ] Lệnh terminal, path, tên biến, giá trị cấu hình giữ nguyên.
- [ ] Bảng giữ số cột, số dòng, căn lề.
- [ ] Link và URL giữ nguyên.
- [ ] Hình, chú thích hình, số hình giữ nguyên.
- [ ] Footnote giữ nguyên số và nội dung.
- [ ] Công thức giữ nguyên ký hiệu.
- [ ] Không đổi dấu ngoặc kép cong thành thẳng nếu tài liệu đang dùng cong.

## Lỗi thường gặp

| Lỗi | Ví dụ | Cách tránh |
|---|---|---|
| Đổi số | 37% → "hơn 30%" | đối chiếu bảng fact |
| Rút gọn tên | "Multimodal Transformer" → "mô hình đa phương thức" | giữ tên gốc lần đầu |
| Đổi định lượng | "một số" → "phần lớn" | giữ đúng mức |
| Nâng mức chắc chắn | "có thể giảm" → "giúp giảm" | giữ hedging |
| Đổi nhân quả | "liên quan" → "dẫn đến" | giữ quan hệ gốc |
| Mất điều kiện | bỏ "trên tập kiểm thử" | giữ phạm vi |
| Mất định dạng | gộp heading, xoá bảng | kiểm tra cấu trúc |
| Thêm ví dụ | tự thêm dataset khác | không thêm fact |
| Đổi ngôn ngữ | đoạn Anh thành Việt | giữ ngôn ngữ đoạn |
| Thêm slang | "quá đỉnh", "cực cháy" | giữ giọng học thuật |

## Khi thiếu fact

Nếu câu cần một chi tiết không có trong bản gốc:

1. Không đoán.
2. Viết câu đơn giản hơn, giữ nghĩa gốc.
3. Hoặc hỏi người dùng.
4. Ghi vào "Cần kiểm lại" nếu chưa giải quyết.

## Quy tắc revert

Nếu một thay đổi làm mất hoặc đổi fact:

1. Hoàn nguyên câu đó về bản gốc.
2. Ghi lý do vào "Cần kiểm lại".
3. Không cố sửa lại bằng cách thêm fact mới.

## Ví dụ

Bản gốc:

> Trên Kinetics-400, mô hình đạt 81,5% top-1, cao hơn baseline 2,3 điểm phần trăm. Kết quả này gợi ý rằng tiền huấn luyện tự giám sát có thể giúp giảm nhu cầu dữ liệu gán nhãn.

Bản sửa sai:

> Trên Kinetics-400, mô hình đạt hơn 80% top-1 và vượt baseline đáng kể, chứng minh tiền huấn luyện tự giám sát giúp giảm mạnh nhu cầu dữ liệu gán nhãn.

Lỗi: đổi 81,5% thành "hơn 80%", đổi 2,3 điểm thành "đáng kể", đổi "gợi ý/có thể" thành "chứng minh/giúp giảm mạnh".

Bản sửa đúng:

> Trên Kinetics-400, mô hình đạt 81,5% top-1, cao hơn baseline 2,3 điểm phần trăm. Kết quả gợi ý rằng tiền huấn luyện tự giám sát có thể giảm nhu cầu dữ liệu gán nhãn.
