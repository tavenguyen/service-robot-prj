# NumPy, Pandas 2.x, Polars & DuckDB

Tài liệu kỹ thuật về tính toán mảng với NumPy, viết pipeline Pandas 2.x an toàn với Copy-on-Write và xử lý dữ liệu lớn bằng Polars / DuckDB trên định dạng Parquet/JSONL.

## 1. NumPy: Vectorization, Broadcasting, View vs Copy & `default_rng`

### Vectorization & kiểm soát shape khi Broadcasting

Broadcasting tự mở rộng trục kích thước `1`, nên rất dễ cộng nhầm `(N,)` với `(N, 1)` thành ma trận `(N, N)` gây tràn RAM âm thầm. Luôn khẳng định `ndim` / `shape` ở ranh giới hàm.

```python
import numpy as np
import numpy.typing as npt


def zscore_columns(matrix: npt.NDArray[np.float32], eps: float = 1e-6) -> npt.NDArray[np.float32]:
    if matrix.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {matrix.shape}")
    mean = matrix.mean(axis=0, keepdims=True)
    std = matrix.std(axis=0, keepdims=True)
    return ((matrix - mean) / np.maximum(std, eps)).astype(np.float32, copy=False)
```

### View vs Copy & Chọn `dtype` tiết kiệm RAM

- **Basic slicing** (`arr[:, :10]`) trả về **view** dùng chung bộ nhớ với `arr`; sửa trên view sẽ làm đổi mảng gốc.
- **Fancy indexing** (`arr[[0, 2, 5]]`) và **boolean indexing** (`arr[arr > 0]`) luôn trả về **copy**.
- Khi cần tách dữ liệu để chỉnh sửa độc lập, gọi `.copy()` tường minh; ưu tiên `np.float32` / `np.int32` thay `float64` / `int64` khi độ chính xác 32-bit là đủ (giảm 50% RAM).

```python
base = np.arange(12, dtype=np.int32).reshape(3, 4)
slice_view = base[:, :2]
fancy_copy = base[[0, 2], :]
assert np.shares_memory(base, slice_view)
assert not np.shares_memory(base, fancy_copy)
```

### Reproducible Randomness với `np.random.default_rng`

```python
def sample_indices(n_items: int, k: int, seed: int = 42) -> npt.NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    return rng.choice(n_items, size=min(k, n_items), replace=False)
```

Không gọi `np.random.seed(42)` vì nó thay đổi global RNG state và làm test/module khác mất tính độc lập.

## 2. Pandas 2.x: Copy-on-Write, Method Chaining & Nullable Dtypes

### Bật Copy-on-Write và dùng `.pipe()` / `.assign()` / `.loc`

Copy-on-Write (CoW) loại bỏ lỗi `SettingWithCopyWarning` khó đoán và tránh copy thừa cho tới khi thực sự ghi.

```python
import numpy as np
import pandas as pd

pd.options.mode.copy_on_write = True


def normalize_manifest_df(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.loc[df["duration_sec"] > 0]
        .assign(
            source=lambda d: d["source"].astype("string").str.strip().str.lower(),
            is_long=lambda d: d["duration_sec"] >= 60.0,
            risk_bucket=lambda d: np.select(
                [d["score"] >= 0.8, d["score"] >= 0.5],
                ["high", "medium"],
                default="low",
            ),
        )
    )


# Nối các bước thuần qua .pipe()
clean_df = raw_df.pipe(normalize_manifest_df)
```

### Giữ nguyên `NA` cho nhãn chưa gán (Nullable Dtypes)

Khi làm việc với nhãn nhị phân có mẫu `unknown`/`pending` (chưa gán nhãn), dùng nullable dtype `"Int64"` hoặc `"boolean"` thay cho `int64`/`float64`, và tuyệt đối không gọi `.fillna(0)`:

```python
labels = pd.Series([1, 0, pd.NA, 1], dtype="Int64")
labeled_only = labels.dropna()
positive_rate = float(labeled_only.mean())  # tính trên 3 mẫu đã gán nhãn (2/3), không bị 2/4
```

## 3. Polars (`LazyFrame`) & DuckDB với Parquet / JSONL

Khi dữ liệu từ vài trăm MB đến nhiều GB, dùng `pl.scan_ndjson` / `pl.scan_parquet` để chỉ đọc cột cần thiết và xử lý theo luồng (streaming), không dùng `fillna(0)`.

```python
import polars as pl

# Đọc lazy từ JSONL lớn, giữ nguyên null ở cột nhãn để tính tỉ lệ dương chính xác
summary_df = (
    pl.scan_ndjson("data/manifest.jsonl")
    .filter(pl.col("split").is_in(["train", "val", "test"]))
    .group_by("split")
    .agg(
        total_rows=pl.len(),
        labeled_rows=pl.col("violence").is_not_null().sum(),
        positives=(pl.col("violence") == 1).sum(),
        positive_rate=pl.col("violence").drop_nulls().mean(),
    )
    .sort("split")
    .collect()
)

# Xuất tập con đã lọc từ JSONL lớn thẳng sang Parquet không cần nạp hết vào RAM
(
    pl.scan_ndjson("data/manifest.jsonl")
    .filter(pl.col("violence").is_not_null())
    .select(["video_id", "split", "source", "violence"])
    .sink_parquet("data/violence_labeled.parquet")
)
```

### Truy vấn nhanh bằng DuckDB

DuckDB chạy SQL trực tiếp trên file Parquet hoặc JSONL với cơ chế out-of-core:

```python
import duckdb

stats_pl = duckdb.sql(
    """
    SELECT
        source,
        COUNT(*) AS total,
        COUNT(violence) AS labeled,
        AVG(CAST(violence AS DOUBLE)) AS positive_rate
    FROM read_parquet('data/violence_labeled.parquet')
    GROUP BY source
    ORDER BY total DESC
    """
).pl()
```
