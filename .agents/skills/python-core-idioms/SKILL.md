---
name: python-core-idioms
description: >
  Hướng dẫn viết, tối ưu và chuẩn hóa code Core Python theo phong cách Pythonic
  (Python 3.10–3.13): data model, iterators/generators, modern typing, context
  managers, decorators, exception design, pathlib, concurrency và toolchain
  uv/ruff/mypy. Dùng khi viết module Python mới, nâng cấp code cũ lên chuẩn
  hiện đại, hoặc tối ưu pipeline xử lý dữ liệu và tài nguyên.
---

# Python Core Idioms

Skill này cung cấp chuẩn mực xây dựng code Core Python tích cực: rõ ý định, an toàn kiểu, tiết kiệm bộ nhớ và tận dụng tối đa standard library hiện đại.

## Phạm vi & Khi nào dùng

### Nên dùng khi

- Viết mới hoặc chuẩn hóa module Core Python (xử lý dữ liệu, CLI, pipeline, tiện ích dùng chung).
- Thiết kế hàm, generator pipeline, iterator, decorator, context manager và phân cấp custom exception.
- Áp dụng modern typing (Python 3.10+), `pathlib`, `collections`, `itertools`, `functools`, `asyncio` và `concurrent.futures`.

### Không dùng hoặc cần phối hợp skill khác

- **Thiết kế class, OOP, composition, `Protocol`, `dataclass` hoặc tách module lớn**: dùng `python-oop-modules` và `clean-code`.
- **Rà soát lỗi thường gặp, bẫy hạ tầng, bảo mật hoặc review PR**: dùng `python-anti-patterns` và `code-review-excellence`.
- **Đánh giá độ sạch code theo thang điểm, đặt tên và refactor phạm vi nhỏ**: dùng `clean-code`.

## Nguyên tắc Core Python cốt lõi

1. **EAFP ưu tiên hơn LBYL**:
   - Thử thao tác và bắt đúng ngoại lệ cụ thể (`try ... except KeyError`, `FileNotFoundError`) khi kiểm tra trước vừa dư thừa vừa dễ dính race condition.
   - Dùng LBYL (`if ...`) khi điều kiện kiểm tra rẻ, tường minh hoặc nhánh không thỏa là luồng nghiệp vụ bình thường.
2. **Lazy Evaluation cho luồng dữ liệu lớn**:
   - Ưu tiên generator (`yield`, `yield from`), generator expression và `itertools` để giữ mức RAM gần như `O(1)`.
   - Chỉ materialize sang `list`, `dict`, `set` ở ranh giới thực sự cần `len()`, random indexing hoặc duyệt nhiều lần.
3. **Explicit Data Model**:
   - Cài đặt đúng dunder methods (`__repr__`, `__eq__`, `__hash__`, `__len__`, `__iter__`, `__getitem__`, `__call__`, `__enter__`/`__exit__`).
   - Giúp object hòa nhập tự nhiên với built-in Python (`len()`, `for`, `in`, `with`) thay vì tự chế tên method lạ.
4. **Type-Driven Design**:
   - Khai báo chữ ký rõ bằng cú pháp Python 3.10+ (`X | Y`, `list[T]`, `Sequence`, `Mapping`, `Iterable`, `TypedDict`, `NewType`, `ParamSpec`).
   - Áp dụng nguyên tắc *accept abstract, return concrete*: tham số nhận kiểu trừu tượng nhất đủ dùng, kết quả trả về dùng kiểu cụ thể.
5. **Resource Safety**:
   - Mọi tài nguyên cần đóng hoặc hoàn tác (file, socket, lock, temporary file) phải đi qua `with`, `@contextmanager` hoặc `contextlib.ExitStack`.
6. **Modern Stdlib First**:
   - Tận dụng `pathlib.Path`, `collections`, `itertools`, `functools`, `asyncio.TaskGroup` trước khi tự viết tiện ích lặp lại hoặc cài thêm thư viện ngoài.

## Quy trình viết/chuẩn hóa một module Core Python

Thực hiện tuần tự 5 bước sau khi tạo mới hoặc nâng cấp module:

1. **Chốt hợp đồng kiểu và ngoại lệ**:
   - Định nghĩa `TypedDict`, `NewType`, `Literal` và kiểu trả về cụ thể cho API public.
   - Thiết kế custom exception phân cấp theo domain; luôn giữ chuỗi nguyên nhân bằng `raise DomainError(...) from err`.
2. **Xây dựng luồng xử lý dữ liệu lazy**:
   - Dùng `pathlib.Path` thay chuỗi đường dẫn hoặc các hàm `os.path`.
   - Tách bước đọc, lọc, biến đổi thành các generator nhỏ ghép nối qua `yield` và `yield from`.
3. **Hoàn thiện Data Model và tiện ích hàm**:
   - Bổ sung `__repr__` rõ ràng cho mọi kiểu dữ liệu tự định nghĩa; cân nhắc `__eq__`/`__hash__` nếu dùng làm key.
   - Chọn đúng công cụ từ `collections` (`Counter`, `defaultdict`, `deque`, `ChainMap`) và `functools` (`cache`, `partial`, `singledispatch`, `wraps`).
4. **Chọn mô hình concurrency và quản lý tài nguyên**:
   - Dùng `ExitStack` khi số lượng tài nguyên cần mở chỉ xác định được tại runtime.
   - Tách biệt I/O-bound (`asyncio.TaskGroup` + `asyncio.Semaphore`, hoặc `asyncio.to_thread` cho hàm sync) với CPU-bound (`ProcessPoolExecutor`).
5. **Xác minh tĩnh và kiểm thử**:
   - Chạy formatter, linter, type checker và unit test trước khi bàn giao để bảo đảm cả style, type safety lẫn hành vi runtime.

## Bảng tra cứu nhanh

| Tình huống | Công cụ / Idiom Python chuẩn |
|---|---|
| Thao tác đường dẫn, đọc/ghi file gọn | `pathlib.Path` (`read_text`, `glob`, `/`, `with_suffix`) |
| Stream file / JSONL lớn không tràn RAM | Generator function (`yield`, `yield from`) + `with` |
| Cắt lát, gom batch, nối stream, gom nhóm | `itertools.islice`, `batched` (3.12+), `chain`, `groupby` |
| Đếm tần suất / gom nhóm / sliding window / layered config | `collections.Counter`, `defaultdict`, `deque(maxlen=...)`, `ChainMap` |
| Quản lý nhiều context mở động tại runtime | `contextlib.ExitStack` |
| Tạo context manager nhẹ cho setup/teardown | `@contextlib.contextmanager` |
| Viết decorator giữ metadata và signature | `@functools.wraps` kết hợp `ParamSpec` |
| Memoization hàm thuần khiết | `@functools.cache` hoặc `@functools.lru_cache(maxsize=...)` |
| Đa hình theo kiểu đối số cho hàm độc lập | `@functools.singledispatch` |
| Chữ ký hàm linh hoạt nhưng đầu ra chắc chắn | Nhận `Sequence`/`Mapping`/`Iterable`, trả `list`/`dict` |
| Tác vụ I/O đồng thời có giới hạn băng thông | `asyncio.TaskGroup` + `asyncio.Semaphore` |
| Tác vụ CPU-bound pure Python tránh GIL | `concurrent.futures.ProcessPoolExecutor` |
| Bắt nhiều loại lỗi riêng biệt từ `TaskGroup` | `ExceptionGroup` + `except*` (Python 3.11+) |

## Guardrails

- **Không lạm dụng metaprogramming hay one-liner rối rắm**: Comprehension lồng >= 2 tầng hoặc biểu thức `:=` khó đọc phải tách thành vòng lặp `for` hoặc helper function đặt tên rõ nghĩa.
- **Không dùng mutable default argument**: Tránh `def add_item(x: str, target: list[str] = [])`; luôn dùng `target: list[str] | None = None` rồi khởi tạo trong thân hàm.
- **Không nuốt ngoại lệ**: Tránh `except:` hoặc `except Exception: pass`; luôn bắt lỗi hẹp, ghi log có ngữ cảnh hoặc bọc lại bằng `raise ... from err`.
- **Không gọi tác vụ blocking trong event loop**: Không đặt `time.sleep`, `requests.get`, hay đọc file lớn đồng bộ trực tiếp trong `async def`; dùng thư viện async hoặc bọc bằng `asyncio.to_thread`.
- **Không lặp lại checklist anti-patterns**: Khi cần rà soát bẫy kiến trúc, bảo mật hoặc lỗi code thường gặp, đối chiếu `.agents/skills/python-anti-patterns/SKILL.md`.

## Tương thích phiên bản Python (3.10–3.13)

| Phiên bản | Tính năng chuẩn nên ưu tiên | Thay thế khi target thấp hơn |
|---|---|---|
| **3.10+** | Union `X \| Y`, structural pattern matching `match/case` | `from __future__ import annotations` hoặc `Union` |
| **3.11+** | `typing.Self`, `asyncio.TaskGroup`, `ExceptionGroup` / `except*`, `tomllib` | `typing_extensions.Self`, `asyncio.gather`, `tomli` |
| **3.12+** | `itertools.batched`, cú pháp generic PEP 695 (`def f[T](...)`) | `islice` loop, `TypeVar("T")` |
| **3.13+** | `warnings.deprecated`, cải tiến typing (`ReadOnly` trên `TypedDict`) | `typing_extensions` |

### Mẫu tổng hợp nhanh (Typing + `Path` + Lazy Generator + EAFP)

```python
from collections.abc import Iterator
from pathlib import Path


def iter_nonempty_lines(path: Path) -> Iterator[str]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            for raw in handle:
                if line := raw.strip():
                    yield line
    except OSError as err:
        raise RuntimeError(f"Cannot read {path}") from err
```

## Checklist xác minh nhanh

- [ ] Tất cả hàm public có type annotation đầy đủ theo chuẩn 3.10+ (`|`, built-in generics), không dùng `List`/`Dict`/`Optional` cũ.
- [ ] Pipeline dữ liệu lớn chạy lazy, không nạp thừa toàn bộ dữ liệu vào `list`.
- [ ] Mọi file/tài nguyên đi qua `with` hoặc `ExitStack`; ngoại lệ giữ nguyên ngữ cảnh với `from err`.
- [ ] Không có mutable default, bare `except`, hay blocking call trong `async def`.
- [ ] Chạy qua bộ lệnh kiểm tra chuẩn:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests    # hoặc: uv run pyright
uv run pytest -q
```

## Tài liệu tham chiếu

- [references/data-model-and-iterators.md](references/data-model-and-iterators.md): Python Data Model, generators, lazy data pipelines, `itertools`, tiêu chí chọn comprehension vs vòng lặp `for`, `collections`, `pathlib.Path` và `functools`.
- [references/typing-and-concurrency.md](references/typing-and-concurrency.md): Modern typing 3.10–3.13, context managers (`@contextmanager`, `ExitStack`), decorators với `ParamSpec`, exception hierarchy & `ExceptionGroup`, concurrency decision matrix và cấu hình `pyproject.toml` (`uv`/`ruff`/`mypy`/`pytest`).
