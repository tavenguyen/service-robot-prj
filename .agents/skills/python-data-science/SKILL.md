---
name: python-data-science
description: >
  Hướng dẫn sử dụng các công cụ Data Science trong Python (NumPy, Pandas 2.x,
  Polars, DuckDB, Parquet/JSONL, Matplotlib/Seaborn) để thực hiện EDA, tiền xử
  lý dữ liệu bảng/manifest, tối ưu bộ nhớ và chống rò rỉ dữ liệu. Dùng khi
  phân tích dữ liệu khám phá, xử lý dữ liệu lớn bằng dataframe, vẽ biểu đồ báo
  cáo hoặc chuẩn bị đặc trưng trước khi huấn luyện mô hình.
---

# Python Data Science Tools & EDA

Skill này quy chuẩn cách dùng NumPy, Pandas 2.x, Polars, DuckDB và Matplotlib/Seaborn để xử lý dữ liệu chính xác, tái lập, tiết kiệm RAM và không gây data leakage.

## Phạm vi & Khi nào dùng

### Nên dùng khi

- Khám phá dữ liệu (EDA), kiểm tra phân bố nhãn, missing/null và phát hiện bất thường theo nguồn hoặc split.
- Biến đổi, lọc, tổng hợp dữ liệu bảng/manifest bằng NumPy, Pandas 2.x, Polars hoặc DuckDB.
- Vẽ biểu đồ phân tích và lưu hình ảnh tự động trong script/pipeline.

### Không dùng hoặc cần phối hợp skill khác

- **Audit manifest huấn luyện đa nhãn theo quy ước riêng của repo này** (nhãn `pending` vs `active`, rò rỉ `video_id`, gradient imbalance): chạy `dataset-audit` trước.
- **Huấn luyện, đánh giá PyTorch/scikit-learn và tối ưu tensor trên GPU**: dùng `python-ml-libraries`.
- **Xây dựng generator/iterator thuần Python hoặc CLI/API**: dùng `python-core-idioms` và `python-frameworks`.

## Chọn công cụ theo quy mô & bài toán

| Bài toán / Quy mô | Công cụ ưu tiên | Lý do chính |
|---|---|---|
| Tính toán mảng số, ma trận, khoảng cách, ngưỡng | **NumPy** (`float32`/`int32`) | Vectorization nhanh, kiểm soát chặt `dtype` và bộ nhớ |
| Bảng nhỏ-vừa (< vài trăm MB), EDA tương tác, nối với sklearn | **Pandas 2.x** (bật CoW) | Hệ sinh thái rộng, tích hợp trực tiếp thư viện ML |
| File Parquet/JSONL lớn (> vài trăm MB) hoặc pipeline ETL | **Polars** (`LazyFrame`) | Thực thi lazy, đa luồng, `sink_parquet` không tràn RAM |
| Join/GroupBy SQL nhanh trên nhiều file Parquet/JSONL | **DuckDB** | Chạy SQL trực tiếp trên file ngoài RAM (out-of-core) |
| Lưu trữ dữ liệu bảng trung gian thay CSV | **Parquet** (hoặc JSONL cho stream text) | Giữ đúng schema/dtype, nén cột nhỏ và đọc nhanh hơn CSV |

## 6 nguyên tắc cốt lõi Data Science Engineering

1. **Vectorization & Memory Discipline**:
   - Thay vòng lặp Python bằng thao tác vector hóa và broadcasting có kiểm soát shape rõ ràng (`assert arr.ndim == 2`).
   - Chọn `dtype` phù hợp (`float32`, `int32`, `category` / `Enum`) thay vì mặc định `float64`/`object`; hiểu rõ slice là *view* còn fancy indexing tạo *copy*.
2. **Reproducible Randomness**:
   - Luôn khởi tạo generator cục bộ `rng = np.random.default_rng(seed)` và truyền `rng` qua tham số hàm; không gọi global `np.random.seed(...)` làm ảnh hưởng chéo giữa các module.
3. **Functional Method Chaining & Copy-on-Write**:
   - Bật `pd.options.mode.copy_on_write = True` trên Pandas 2.x; viết biến đổi qua `.pipe()`, `.assign()`, `.loc[...]`.
   - Tuyệt đối tránh `.iterrows()` và chained indexing (`df[cond]["col"] = val`).
4. **Lazy & Columnar First cho dữ liệu lớn**:
   - Khi đọc dataset lớn, ưu tiên Parquet + `pl.scan_parquet` / `pl.scan_ndjson` hoặc `duckdb.sql(...)` để lọc cột và dòng sớm (projection & predicate pushdown) trước khi đưa vào RAM.
5. **Bảo toàn ngữ nghĩa Missing / Unknown**:
   - Phân biệt rạch ròi giữa `null`/`NaN` (`unknown` hoặc nhãn `pending` chưa gán) với giá trị `0`.
   - Không `fillna(0)` mù quáng vì sẽ làm méo phân bố thống kê và biến mẫu chưa gán nhãn thành nhãn âm giả.
6. **Anti-Leakage EDA & OO Visualization**:
   - Kiểm tra trùng lặp và tách split theo group/entity (`video_id`, `user_id`) **trước** khi tính thống kê chuẩn hóa hoặc ngưỡng lọc.
   - Vẽ biểu đồ bằng Matplotlib OO API (`fig, ax = plt.subplots(...)`) và luôn gọi `plt.close(fig)` trong `finally`.

## Quy trình 5 bước EDA & Tiền xử lý dữ liệu sạch

1. **Kiểm tra hợp đồng schema và tính toàn vẹn ID**:
   - Xác minh tên cột, `dtype`, bản ghi trùng lặp và kiểm tra giao nhau giữa `train`/`val`/`test` theo group entity (`video_id`).
2. **Định lượng Missing / Unknown theo từng nguồn**:
   - Thống kê tỉ lệ `null` theo cột và theo nguồn thu thập; giữ nguyên `NA` cho giá trị chưa biết thay vì điền `0` mặc định.
3. **Phân tích phân bố và mất cân bằng lớp**:
   - Chỉ tính trên tập đã tách split (`train` cho việc chọn ngưỡng/chuẩn hóa); báo cáo đầy đủ số mẫu dương, tổng mẫu đã gán nhãn và positive rate.
4. **Viết pipeline biến đổi vector hóa, bất biến nguồn**:
   - Dùng `.pipe()`/`.assign()` trên Pandas 2.x hoặc `LazyFrame` trên Polars; lưu tập đã làm sạch ra Parquet kèm schema rõ ràng.
5. **Xuất biểu đồ kiểm chứng có quản lý bộ nhớ**:
   - Tạo biểu đồ bằng `fig, ax` (OO API), ghi rõ đơn vị trục/cỡ mẫu, lưu file `dpi=300` và luôn đóng figure qua `plt.close(fig)`.

## Guardrails

- **Không dùng `.iterrows()` trên dữ liệu lớn**: Chuyển sang vectorization (`np.where`, `np.select`), `.map()` hoặc Polars expression.
- **Không dùng `np.random.seed(...)` global**: Luôn dùng `np.random.default_rng(seed)` cục bộ.
- **Không `fillna(0)` trên cột nhãn hoặc đặc trưng chưa hiểu nguyên nhân missing**: Phải giữ `NA`/`null` hoặc thêm cột cờ `is_missing` và fit imputer chỉ trên `train`.
- **Không dùng `pyplot` state machine (`plt.plot`, `plt.title`) trong hàm dùng lại**: Luôn truyền `ax` theo OO API và đóng `fig` trong `try ... finally: plt.close(fig)`.
- **Không tính scaler, imputer, quantile hoặc chọn feature trên toàn bộ dataset trước khi split**: Mọi tham số thống kê chỉ được fit trên `train`.

## Bảng tra cứu nhanh

| Tình huống | Idiom / Công cụ chuẩn |
|---|---|
| Lấy mẫu / xáo trộn tái lập không ảnh hưởng global | `rng = np.random.default_rng(seed)` |
| Giảm RAM mảng số & dataframe | `np.float32`, `np.int32`, `category`, Parquet |
| Biến đổi Pandas sạch, tránh `SettingWithCopyWarning` | `pd.options.mode.copy_on_write = True` + `.pipe()` + `.assign()` |
| Tính tỉ lệ dương trên cột nhãn có `unknown`/`pending` | Giữ `pd.NA`/`null`, lọc `.is_not_null()` hoặc `.dropna()` trước khi `.mean()` |
| Lọc/tổng hợp JSONL hoặc Parquet lớn ngoài RAM | `pl.scan_ndjson(...).filter(...).sink_parquet(...)` hoặc `duckdb.sql(...)` |
| Vẽ biểu đồ trong pipeline batch không tràn RAM | `fig, ax = plt.subplots(...)` kèm `try ... finally: plt.close(fig)` |

### Mẫu tổng hợp nhanh (Safe Label Rate trên Polars LazyFrame)

```python
import polars as pl

stats = (
    pl.scan_ndjson("data/manifest.jsonl")
    .group_by("split")
    .agg(
        total=pl.len(),
        labeled=pl.col("violence").is_not_null().sum(),
        pos_rate=pl.col("violence").drop_nulls().mean(),
    )
    .collect()
)
```

## Checklist xác minh nhanh

- [ ] Kiểm tra giao nhau theo group ID giữa `train`/`val`/`test` cho kết quả bằng `0`.
- [ ] Các bước ngẫu nhiên đều nhận `rng: np.random.Generator` hoặc `seed` tường minh.
- [ ] Không còn `.iterrows()`, chained indexing, `fillna(0)` mù quáng, hay rò rỉ thông tin từ `val`/`test`.
- [ ] Mọi hàm vẽ biểu đồ đóng `fig` bằng `plt.close(fig)` trong `finally`.
- [ ] Chạy kiểm tra code và test pipeline:

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest -q
```

## Tài liệu tham chiếu

- [references/numpy-and-dataframes.md](references/numpy-and-dataframes.md): Vectorization, broadcasting, view vs copy, `dtype`, `default_rng`, Pandas 2.x CoW + `.pipe()`/`.assign()` + nullable dtypes, Polars `scan_ndjson`/`LazyFrame` và DuckDB trên Parquet/JSONL.
- [references/eda-and-visualization.md](references/eda-and-visualization.md): Checklist EDA có kỷ luật, mẫu Matplotlib OO API + Seaborn kèm `plt.close(fig)` trong `try/finally`, và bảng lỗi Data Leakage phổ biến kèm cách sửa.
