# EDA có kỷ luật, Matplotlib OO API & Chống Data Leakage

Tài liệu hướng dẫn quy trình EDA chuẩn trước khi huấn luyện, kỹ thuật vẽ biểu đồ không rò rỉ bộ nhớ với Matplotlib/Seaborn và bảng kiểm tra chống Data Leakage.

## 1. Checklist EDA có kỷ luật (trước khi đưa vào mô hình)

1. **Schema & `dtype`**: Xác minh đúng tên cột, kiểu dữ liệu (`Int64`/`boolean` cho nhãn có `NA`, `float32` cho đặc trưng số) và đơn vị đo (giây vs mili-giây).
2. **Trùng lặp & Toàn vẹn khóa**: Kiểm tra `df["sample_id"].is_unique` và kiểm tra trùng lặp theo thực thể (`video_id`, `clip_hash`).
3. **Kiểm tra rò rỉ split theo Group Entity**: Xác nhận tập `video_id` giữa `train`, `val`, `test` rời nhau hoàn toàn (`train_ids & val_ids == set()`, `train_ids & test_ids == set()`, `val_ids & test_ids == set()`).
4. **Phân tích Missing / Unknown theo nguồn**: Bóc tách tỉ lệ `null` theo từng cột và từng `source`; phân biệt mẫu thiếu dữ liệu kỹ thuật với nhãn `pending`.
5. **Phân bố lớp mất cân bằng**: Không chỉ nhìn accuracy hay tổng dòng; báo cáo rõ `positives`, `labeled_total`, `unlabeled_total` và `positive_rate = positives / labeled_total` cho từng split.

*(Với manifest huấn luyện đa nhãn của dự án này, kết hợp chạy skill `dataset-audit` để đối soát với `label-registry.json`.)*

## 2. Matplotlib OO API & Seaborn (An toàn bộ nhớ khi chạy batch)

Luôn dùng OO interface (`fig, ax = plt.subplots(...)`), truyền `ax=ax` vào Seaborn và đặt `plt.close(fig)` trong khối `try ... finally` để tránh rò rỉ RAM khi sinh hàng chục biểu đồ trong pipeline.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_positive_rate_by_source(
    summary_df: pd.DataFrame,
    output_path: Path,
    title: str = "Positive Rate by Source",
) -> None:
    required = {"source", "positive_rate"}
    if not required.issubset(summary_df.columns):
        missing = sorted(required - set(summary_df.columns))
        raise ValueError(f"Missing columns for plot: {missing}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    try:
        sns.barplot(
            data=summary_df,
            x="source",
            y="positive_rate",
            ax=ax,
        )
        ax.set_title(title)
        ax.set_xlabel("Data Source")
        ax.set_ylabel("Positive Rate (labeled only)")
        ax.set_ylim(0.0, 1.0)
        ax.tick_params(axis="x", rotation=25)
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)
```

Lưu ý: Không gọi `plt.figure()` hoặc `plt.clf()` rời rạc ngoài kiểm soát `try ... finally`; khi vẽ trong script headless/CI không có màn hình, đặt backend `Agg` (`matplotlib.use("Agg")`) trước khi import `pyplot` hoặc cấu hình `MPLBACKEND=Agg`.

## 3. Bảng lỗi Data Leakage phổ biến & Cách sửa chuẩn

| Sai lầm gây rò rỉ dữ liệu | Vì sao làm sai kết quả đánh giá | Cách sửa chuẩn |
|---|---|---|
| Fit `StandardScaler` / `SimpleImputer` trên toàn bộ dataset trước khi split | Trung bình, độ lệch chuẩn hoặc giá trị điền thiếu đã mang thông tin của `val`/`test` | Chia `train`/`val`/`test` trước; chỉ `.fit()` trên `train` và `.transform()` lên `val`/`test` (tốt nhất bọc trong `sklearn.pipeline.Pipeline`) |
| Chia split ngẫu nhiên theo frame/clip thay vì theo `video_id` | Các frame cùng một video nằm ở cả `train` lẫn `test`, mô hình học thuộc nền/nhân vật | Dùng `GroupShuffleSplit` hoặc `StratifiedGroupKFold` theo `groups=video_id` |
| Loại bỏ outlier hoặc chọn ngưỡng cắt dựa trên phân bố toàn bộ dữ liệu | Quy tắc lọc bị ảnh hưởng bởi mẫu cực trị nằm trong `test` | Xác định ngưỡng lọc outlier chỉ từ phân vị của `train` |
| Tính target encoding / tần suất nhãn theo `source` trên toàn bộ bảng trước khi split | Đặc trưng mã hóa chứa thông tin nhãn của tập `val`/`test` | Chỉ tính thống kê đích bên trong từng fold của `train` (out-of-fold encoding) |
| Chọn feature / hyperparameter dựa trên `test` hoặc EDA chi tiết trên `test` | Quá khớp vào tập `test` ẩn, làm metric không còn phản ánh khả năng tổng quát hóa | Giữ `test` đóng kín cho đánh giá cuối cùng; mọi EDA phân tích lỗi và chọn đặc trưng chỉ làm trên `train`/`val` |
