# Python Data Model, Iterators & Standard Library

Tài liệu tham chiếu chi tiết về Python Data Model, xử lý luồng dữ liệu lazy và các công cụ stdlib thiết yếu (`itertools`, `collections`, `pathlib`, `functools`).

## 1. Python Data Model (Dunder Methods thiết yếu)

Dunder methods giúp object tự định nghĩa tích hợp tự nhiên với cú pháp và built-in của Python (`len()`, `for`, `in`, `==`, `with`).

| Method | Mục đích | Lưu ý quan trọng |
|---|---|---|
| `__repr__` | Chuỗi tái tạo / debug cho developer | Luôn cài đặt trước; nên dạng `ClassName(field=...)` |
| `__str__` | Chuỗi hiển thị thân thiện người dùng | Nếu không có, Python tự fallback sang `__repr__` |
| `__eq__` | So sánh giá trị (`==`) | Trả `NotImplemented` nếu khác kiểu không tương thích |
| `__hash__` | Dùng làm key `dict` hoặc phần tử `set` | Nếu định nghĩa `__eq__` mà muốn hashable, phải cài `__hash__` trên field bất biến |
| `__len__` | Kích thước container (`len(x)`) | Khi thiếu `__bool__`, `len(x) == 0` quyết định truthiness |
| `__iter__` | Duyệt bằng `for x in obj` | Trả về iterator; với container có thể duyệt nhiều lần, trả iterator mới mỗi lần gọi |
| `__getitem__` | Truy cập chỉ mục / slice (`obj[i]`) | Hỗ trợ cả `int` lẫn `slice` khi mô phỏng sequence |
| `__call__` | Gọi instance như hàm (`obj(...)`) | Hữu ích cho stateful callable, policy hoặc strategy nhẹ |
| `__enter__` / `__exit__` | Giao thức `with` | `__exit__` trả `False` (hoặc `None`) trừ khi chủ đích triệt tiêu ngoại lệ |

Ví dụ một cấu trúc dữ liệu nhẹ hỗ trợ giao thức chuẩn:

```python
from collections.abc import Iterator


class WindowBuffer:
    def __init__(self, items: list[str]) -> None:
        self._items = tuple(items)

    def __repr__(self) -> str:
        return f"WindowBuffer(items={list(self._items)!r})"

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[str]:
        return iter(self._items)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, WindowBuffer):
            return NotImplemented
        return self._items == other._items

    def __hash__(self) -> int:
        return hash(self._items)
```

## 2. Iterators, Generators & Lazy Data Pipelines

Generator chỉ tính phần tử kế tiếp khi được kéo (`next()`), giữ mức RAM gần như `O(1)` ngay cả khi file đầu vào hàng triệu dòng.

- Dùng `yield` để phát từng phần tử thay vì tích lũy vào `list` tạm.
- Dùng `yield from sub_iterable` để ủy quyền luồng từ generator con mà không cần vòng lặp bọc ngoài.
- Khi cần đọc toàn bộ nội dung vào bộ nhớ tại điểm cuối (ví dụ thống kê tổng hợp), mới gọi `list()`, `sum()`, `Counter()`.

### Ví dụ: Pipeline đọc và lọc JSONL lớn không tràn RAM

```python
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}") from exc
            if isinstance(record, dict):
                yield record


def iter_valid_samples(paths: list[Path], min_score: float) -> Iterator[dict[str, Any]]:
    for path in paths:
        yield from (
            row
            for row in iter_jsonl(path)
            if float(row.get("score", 0.0)) >= min_score
        )
```

### Công cụ `itertools` thường dùng

- `itertools.islice(iterable, n)`: lấy `n` phần tử đầu hoặc cắt lát trên generator mà không convert sang `list`.
- `itertools.batched(iterable, n)` (Python 3.12+): chia stream thành từng tuple kích thước `n` để xử lý theo batch (API call, DB insert, inference). Với Python 3.10–3.11, dùng `islice` trong vòng lặp `while batch := tuple(islice(it, n))`.
- `itertools.chain.from_iterable(iterables)`: nối phẳng các iterable lười biếng, tránh `sum(lists, [])` gây `O(N^2)`.
- `itertools.groupby(sorted_iterable, key=...)`: gom nhóm liên tiếp; lưu ý dữ liệu **bắt buộc phải được sort theo cùng `key` trước**, và chuyển group sang `list` nếu không tiêu thụ ngay.

```python
from collections.abc import Iterable, Iterator
from itertools import chain, islice
from typing import TypeVar

T = TypeVar("T")


def batched_compat(iterable: Iterable[T], size: int) -> Iterator[tuple[T, ...]]:
    """Chia stream thành các batch kích thước size (tương thích Python < 3.12)."""
    if size < 1:
        raise ValueError("size must be >= 1")
    it = iter(iterable)
    while batch := tuple(islice(it, size)):
        yield batch


# Với Python 3.12+, ưu tiên dùng trực tiếp: from itertools import batched
all_records = chain.from_iterable(iter_jsonl(p) for p in paths)
first_hundred = list(islice(all_records, 100))
```

## 3. Comprehensions vs Generator Expressions vs Vòng lặp `for`

| Hình thức | Khi nên dùng | Khi nên tránh |
|---|---|---|
| `list` / `dict` / `set` comprehension | Cần tập kết quả trong RAM ngay, logic map/filter đơn giản (1 tầng, tối đa 1 `if`) | Side-effect (`print`, `append`, I/O), điều kiện phức tạp, lồng >= 2 tầng |
| Generator expression `(f(x) for x in xs)` | Truyền thẳng vào `sum()`, `any()`, `all()`, `join()`, hoặc nối chuỗi pipeline | Cần duyệt lại nhiều lần, cần `len()` hoặc indexing |
| Vòng lặp `for` tường minh | Có nhiều nhánh `if/elif`, xử lý ngoại lệ `try/except`, ghi log, hoặc cần `break`/trạng thái phụ | Biến đổi 1-1 đơn giản mà list comprehension ngắn và rõ hơn |

Quy tắc thực tế: nếu phải xuống dòng quá 3 đoạn hoặc người đọc mất hơn vài giây để dò thứ tự `for ... for ... if ...`, hãy viết vòng lặp `for` tường minh hoặc tách helper function.

## 4. `collections`, `pathlib.Path` và `functools`

### `collections`

- `Counter`: đếm tần suất, hỗ trợ `.most_common(k)` và phép cộng/trừ giữa hai bảng đếm.
- `defaultdict(list)` / `defaultdict(set)`: gom nhóm theo key mà không phải kiểm tra `if key not in d`.
- `deque(maxlen=N)`: hàng đợi hai đầu `O(1)` cho `append`/`popleft` và sliding window cố định kích thước (`list.pop(0)` tốn `O(N)`).
- `ChainMap`: ghép nhiều dict cấu hình theo thứ tự ưu tiên (ví dụ CLI args -> env -> default config) mà không copy dict.

```python
from collections import ChainMap, Counter, defaultdict, deque

counts = Counter(["safe", "unsafe", "safe"])
by_label: defaultdict[str, list[str]] = defaultdict(list)
recent_events: deque[str] = deque(maxlen=100)
config = ChainMap(cli_overrides, env_config, defaults)
```

### `pathlib.Path` thay `os.path`

Luôn ưu tiên `Path` để biểu diễn đường dẫn như một value object thay vì chuỗi thô:

```python
from pathlib import Path

root = Path("data")
manifest = root / "splits" / "train.jsonl"
manifest.parent.mkdir(parents=True, exist_ok=True)

if manifest.is_file():
    text = manifest.read_text(encoding="utf-8")

# Đổi đuôi file hoặc lấy tên không đuôi
summary_path = manifest.with_suffix(".summary.json")
stem_name = manifest.stem
```

### `functools`

- `@functools.cache` (từ Python 3.9, không giới hạn) và `@functools.lru_cache(maxsize=256)`: memoize hàm thuần khiết có đối số hashable. Không đặt lên method của instance sống lâu nếu muốn tránh giữ tham chiếu `self` gây rò rỉ bộ nhớ (trừ khi dùng `weakref` hoặc cache ở module/staticmethod).
- `functools.partial`: cố định một số tham số trước khi truyền callback vào `map`, `sorted`, hoặc worker pool.
- `@functools.singledispatch`: đa hình theo kiểu đối số đầu tiên cho hàm độc lập mà không cần chuỗi `isinstance` dài dòng.

```python
from functools import cache, partial, singledispatch


@cache
def normalize_tag(raw: str) -> str:
    return raw.strip().lower().replace(" ", "_")


@singledispatch
def serialize_id(value: object) -> str:
    raise TypeError(f"Unsupported ID type: {type(value).__name__}")


@serialize_id.register
def _(value: int) -> str:
    return f"id:{value:08d}"


@serialize_id.register
def _(value: str) -> str:
    return f"id:{value.strip()}"


parse_hex = partial(int, base=16)
```
