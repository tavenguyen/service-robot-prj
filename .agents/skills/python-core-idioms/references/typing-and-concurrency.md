# Modern Typing, Context Managers, Exceptions & Concurrency

Tài liệu tham chiếu về type system hiện đại (Python 3.10–3.13), quản lý tài nguyên, decorators chuẩn, thiết kế exception, mô hình concurrency và cấu hình toolchain.

## 1. Modern Python 3.10–3.13 Typing

### Quy ước chuẩn hóa hiện đại

- Dùng union `X | Y` và `X | None` thay cho `Union[X, Y]`, `Optional[X]` (Python 3.10+).
- Dùng built-in generics `list[T]`, `dict[K, V]`, `set[T]`, `tuple[int, ...]` thay cho `typing.List`, `typing.Dict` (Python 3.9+).
- Import kiểu trừu tượng từ `collections.abc` (`Sequence`, `Mapping`, `Iterable`, `Callable`, `Iterator`) thay vì từ `typing`.
- **Nguyên tắc Robustness**: Tham số hàm nhận kiểu trừu tượng nhất đủ dùng (`Sequence[str]`, `Mapping[str, int]`, `Iterable[Path]`), giá trị trả về dùng kiểu cụ thể (`list[str]`, `dict[str, int]`).

### Các công cụ typing quan trọng

| Công cụ | Mục đích sử dụng |
|---|---|
| `Literal["train", "val", "test"]` | Ràng buộc tập giá trị hằng hợp lệ cho cờ/chế độ |
| `Final[int]` | Đánh dấu hằng số hoặc thuộc tính không được gán lại / override |
| `Annotated[float, "0.0..1.0"]` | Gắn metadata cho validator, CLI (Typer) hoặc FastAPI/Pydantic |
| `TypedDict` | Mô tả dict có schema khóa cố định (JSON payload, config dict) |
| `NewType` | Tạo kiểu định danh tách biệt ở tầng static check (`UserId` vs `VideoId`) |
| `TypeVar` / PEP 695 `[T]` | Hàm/lớp generic bảo toàn quan hệ kiểu giữa đầu vào và đầu ra |
| `ParamSpec` | Bảo toàn chữ ký tham số khi viết decorator |
| `Self` (3.11+) | Kiểu trả về cho method chain hoặc factory method trên class/subclass |

```python
from collections.abc import Iterable, Mapping, Sequence
from typing import Annotated, Final, Literal, NewType, Self, TypedDict

SplitName = Literal["train", "val", "test"]
VideoId = NewType("VideoId", str)
DEFAULT_TIMEOUT: Final[float] = 10.0


class SampleRecord(TypedDict):
    video_id: str
    split: SplitName
    confidence: Annotated[float, "0.0..1.0"]


def filter_by_split(
    records: Iterable[SampleRecord],
    allowed: Sequence[SplitName],
    weights: Mapping[str, float],
) -> list[VideoId]:
    allowed_set = set(allowed)
    return [
        VideoId(r["video_id"])
        for r in records
        if r["split"] in allowed_set and weights.get(r["video_id"], 0.0) > 0.0
    ]


class QueryBuilder:
    def __init__(self) -> None:
        self._limit: int | None = None

    def limit(self, value: int) -> Self:
        self._limit = value
        return self
```

*(Lưu ý: `Self` có sẵn trong `typing` từ Python 3.11; nếu cần chạy trên Python 3.10, dùng `from typing_extensions import Self`.)*

## 2. Context Managers & Decorators chuẩn

### Context Managers (`@contextmanager` và `ExitStack`)

- Dùng `@contextlib.contextmanager` cho tài nguyên đơn giản: code trước `yield` là setup, code trong `finally` sau `yield` luôn chạy khi dọn dẹp.
- Dùng `contextlib.ExitStack` khi số lượng tài nguyên cần mở chỉ biết tại runtime (ví dụ mở danh sách file có độ dài biến đổi).

```python
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import IO


@contextmanager
def atomic_write(target: Path, encoding: str = "utf-8") -> Iterator[IO[str]]:
    tmp_path = target.with_suffix(f"{target.suffix}.tmp")
    try:
        with tmp_path.open("w", encoding=encoding) as handle:
            yield handle
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    else:
        tmp_path.replace(target)


def merge_files(sources: Sequence[Path], destination: Path) -> None:
    with ExitStack() as stack, atomic_write(destination) as out:
        handles = [stack.enter_context(p.open("r", encoding="utf-8")) for p in sources]
        for handle in handles:
            for line in handle:
                out.write(line)
```

### Parameterized Decorator chuẩn với `functools.wraps` và `ParamSpec`

Luôn dùng `@functools.wraps(func)` để giữ `__name__`, `__doc__`, `__wrapped__` và dùng `ParamSpec` để IDE/mypy giữ nguyên gợi ý tham số của hàm gốc.

```python
import logging
import time
from collections.abc import Callable
from functools import wraps
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")
logger = logging.getLogger(__name__)


def retry_on_transient(
    attempts: int = 3,
    delay_seconds: float = 0.2,
    exceptions: tuple[type[Exception], ...] = (TimeoutError, OSError),
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    if attempts < 1:
        raise ValueError("attempts must be >= 1")

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            last_error: Exception | None = None
            for attempt in range(1, attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as err:
                    last_error = err
                    if attempt == attempts:
                        break
                    logger.warning(
                        "Retrying %s (%d/%d) after %s",
                        func.__name__,
                        attempt,
                        attempts,
                        err,
                    )
                    time.sleep(delay_seconds)
            assert last_error is not None
            raise last_error

        return wrapper

    return decorator
```

## 3. Exception Design & `ExceptionGroup`

- **Phân cấp theo domain**: Tạo một base exception cho package/module (`class PipelineError(Exception): ...`), rồi tách nhánh cụ thể (`ManifestValidationError`, `MediaDecodeError`) để caller có thể bắt chung hoặc bắt hẹp.
- **Bảo toàn nguyên nhân gốc**: Dùng `raise DomainError("...") from err` để giữ traceback gốc; chỉ dùng `from None` khi cố tình ẩn chi tiết nội bộ không cần thiết.
- **Xử lý nhiều lỗi đồng thời (Python 3.11+)**: `asyncio.TaskGroup` gom nhiều lỗi vào `ExceptionGroup`; dùng `except* ErrorType as eg:` để bắt từng loại lỗi riêng biệt mà không đánh rơi các lỗi còn lại.

```python
class ClassifierError(Exception):
    """Base exception for classifier pipeline."""


class ManifestError(ClassifierError):
    """Raised when dataset manifest violates schema."""


class InferenceTimeoutError(ClassifierError):
    """Raised when model inference exceeds deadline."""


def load_config_value(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as err:
        raise ManifestError(f"Expected integer, got {raw!r}") from err
```

Xử lý `ExceptionGroup` với `except*`:

```python
try:
    async with asyncio.TaskGroup() as tg:
        for item in items:
            tg.create_task(process_item(item))
except* InferenceTimeoutError as eg:
    logger.error("Timed out tasks: %d", len(eg.exceptions))
except* ManifestError as eg:
    logger.error("Invalid manifest records: %d", len(eg.exceptions))
```

## 4. Concurrency Decision Matrix

| Loại tác vụ | Đặc điểm | Lựa chọn chuẩn | Lưu ý / Bẫy cần tránh |
|---|---|---|---|
| **I/O-bound số lượng lớn** (HTTP, DB async, socket) | Chờ mạng/I/O, dùng thư viện async (`httpx`, `aiohttp`) | `asyncio.TaskGroup` + `asyncio.Semaphore(limit)` | Không gọi hàm sync blocking trong `async def`; giới hạn concurrency bằng `Semaphore` |
| **I/O-bound dùng thư viện sync** (`requests`, SDK cũ, file I/O rời rạc) | Chờ I/O nhưng thư viện không hỗ trợ `async` | `ThreadPoolExecutor` hoặc `asyncio.to_thread` (nếu gọi từ async loop) | Cẩn thận thread-safety khi chia sẻ state |
| **CPU-bound nặng bằng pure Python** (parse, crypto, tính toán số) | Chiếm CPU liên tục | `concurrent.futures.ProcessPoolExecutor` | Tránh **GIL trap** (dùng thread cho CPU-bound Python không tăng tốc); truyền payload gọn để giảm chi phí pickle |
| **CPU-bound bằng C-extension thả GIL** (NumPy, PyTorch, FFmpeg subprocess) | Thư viện giải phóng GIL hoặc chạy tiến trình con | `ThreadPoolExecutor` hoặc `asyncio.create_subprocess_exec` | Theo dõi mức chiếm RAM/VRAM thực tế khi tăng worker |

Ví dụ I/O-bound có kiểm soát đồng thời bằng `TaskGroup` và `Semaphore`:

```python
import asyncio
from collections.abc import Sequence


async def fetch_one(url: str, sem: asyncio.Semaphore) -> str:
    async with sem:
        return await asyncio.to_thread(_blocking_fetch, url)


def _blocking_fetch(url: str) -> str:
    return f"ok:{url}"


async def fetch_all(urls: Sequence[str], max_concurrency: int = 8) -> list[str]:
    sem = asyncio.Semaphore(max_concurrency)
    async with asyncio.TaskGroup() as tg:
        tasks = [tg.create_task(fetch_one(url, sem)) for url in urls]
    return [task.result() for task in tasks]
```

## 5. Toolchain Configuration Snippet (`pyproject.toml`)

Cấu hình gợi ý cho `uv` + `ruff` + `mypy` + `pytest`:

```toml
[project]
name = "my-package"
version = "0.1.0"
requires-python = ">=3.11"

[tool.ruff]
target-version = "py311"
line-length = 100

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "ASYNC", "RUF"]

[tool.mypy]
python_version = "3.11"
strict = true
warn_unused_configs = true
warn_unreachable = true

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra -q"
```

Chạy kiểm tra cục bộ với `uv`:

```bash
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest
```
