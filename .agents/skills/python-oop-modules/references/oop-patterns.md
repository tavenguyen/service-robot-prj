# Pythonic OOP Patterns

Tài liệu chi tiết về thiết kế class hiện đại trên Python 3.11+: `dataclass`, encapsulation đúng mức, `Protocol` vs `ABC`, composition với Dependency Injection, lightweight patterns và `StrEnum`.

## 1. Value Objects & Invariant với `@dataclass`

Ưu tiên `@dataclass(frozen=True, slots=True, kw_only=True)` cho Value Object và cấu hình:
- `frozen=True`: ngăn sửa ngoài ý muốn sau khi tạo và tự sinh `__hash__` nếu mọi trường đều hashable.
- `slots=True`: bỏ `__dict__` từng instance, giảm bộ nhớ và chặn gán thuộc tính sai tên.
- `kw_only=True`: bắt buộc truyền tên tham số khi khởi tạo, tránh nhầm thứ tự ở các class có nhiều trường cùng kiểu (`float`, `str`).
- `field(default_factory=...)`: bắt buộc dùng cho mặc định là container (`tuple`, `frozenset`, `dict` nếu mutable).
- `__post_init__`: kiểm tra invariant ngay khi khởi tạo; nếu cần chuẩn hóa giá trị trên frozen dataclass, dùng `object.__setattr__(self, "field", normalized)`.

```python
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True, kw_only=True)
class ThresholdConfig:
    violence: float = 0.7
    adult: float = 0.8
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        for name, value in (("violence", self.violence), ("adult", self.adult)):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} threshold must be in [0.0, 1.0], got {value}")
        normalized = tuple(t.strip().lower() for t in self.tags if t.strip())
        object.__setattr__(self, "tags", normalized)
```

## 2. Encapsulation Pythonic (Không viết Java-style Getters/Setters)

- Dùng attribute công khai mặc định (`config.violence`); Python không cần `get_violence()` / `set_violence()`.
- Dùng một dấu gạch dưới `_internal` để đánh dấu thành phần nội bộ không thuộc public API.
- Dùng `@property` cho thuộc tính suy dẫn (computed attribute) hoặc khi cần giữ public attribute ổn định nhưng bổ sung validation khi đọc/ghi.
- Tránh name mangling `__attr` (hai gạch dưới) trong hầu hết trường hợp vì gây khó debug và test; chỉ dùng khi thiết kế base class có nguy cơ đụng tên thuộc tính với subclass bên ngoài.

```python
from collections import deque


class ScoreWindow:
    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self._capacity = capacity
        self._scores: deque[float] = deque(maxlen=capacity)

    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def average(self) -> float:
        if not self._scores:
            return 0.0
        return sum(self._scores) / len(self._scores)

    def push(self, score: float) -> None:
        if not 0.0 <= score <= 1.0:
            raise ValueError("score must be in [0.0, 1.0]")
        self._scores.append(score)
```

## 3. `typing.Protocol` vs `abc.ABC`

| Tiêu chí | `typing.Protocol` (Structural) | `abc.ABC` (Nominal) |
|---|---|---|
| Cách thỏa mãn interface | Chỉ cần có đúng method/signature | Phải kế thừa tường minh từ class cha |
| Phù hợp cho | DI, ranh giới `services` <-> `adapters`, test fake | Họ lớp chia sẻ template method hoặc helper nội bộ |
| Độ gắn kết (coupling) | Rất thấp (caller tự định nghĩa Protocol cần dùng) | Cao hơn (mọi implementation phụ thuộc class cha) |
| Kiểm tra runtime | Cần `@runtime_checkable` (chỉ kiểm tra tên attr/method, không kiểm tra type hint của tham số) | `isinstance(x, MyABC)` kiểm tra theo cây kế thừa |

Lưu ý với `@runtime_checkable`: chỉ dùng khi thực sự cần kiểm tra sự tồn tại của method lúc runtime (ví dụ plugin loader). Không dựa vào `isinstance` với `Protocol` để thay cho static type checking vì nó không kiểm tra chữ ký tham số hay kiểu trả về.

## 4. Composition + Dependency Injection (Pipeline / Scorer)

Định nghĩa `Protocol` tại nơi sử dụng (consumer) và truyền implementation qua `__init__`. Cách này giúp test logic phối hợp bằng fake nhẹ mà không phải tải model thật.

```python
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


class AudioEncoder(Protocol):
    def encode_audio(self, samples: Sequence[float]) -> list[float]: ...


class VideoEncoder(Protocol):
    def encode_frames(self, frame_paths: Sequence[str]) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class ModerationScore:
    risk_score: float
    flagged: bool


class MultimodalScorer:
    def __init__(
        self,
        audio_encoder: AudioEncoder,
        video_encoder: VideoEncoder,
        threshold: float = 0.65,
    ) -> None:
        self._audio_encoder = audio_encoder
        self._video_encoder = video_encoder
        self._threshold = threshold

    def score(
        self,
        audio_samples: Sequence[float],
        frame_paths: Sequence[str],
    ) -> ModerationScore:
        audio_vec = self._audio_encoder.encode_audio(audio_samples)
        video_vec = self._video_encoder.encode_frames(frame_paths)
        combined = (sum(audio_vec) + sum(video_vec)) / max(
            len(audio_vec) + len(video_vec), 1
        )
        risk = max(0.0, min(1.0, combined))
        return ModerationScore(risk_score=risk, flagged=risk >= self._threshold)
```

Khi dùng `abc.ABC` cho trường hợp chia sẻ khung xử lý chung:

```python
from abc import ABC, abstractmethod


class BaseExtractor(ABC):
    def extract(self, source: str) -> list[float]:
        raw = self._load(source)
        return [round(v, 4) for v in raw]

    @abstractmethod
    def _load(self, source: str) -> list[float]:
        raise NotImplementedError
```

## 5. Lightweight Pythonic Replacements cho GoF Patterns

### Factory -> Registry `dict` + Decorator đăng ký

Thay vì tạo `AbstractFactory`, `ConcreteFactoryA`, `ConcreteFactoryB`, dùng bảng ánh xạ tên sang hàm hoặc class tạo đối tượng:

```python
from collections.abc import Callable

ScorerFn = Callable[[list[float]], float]
_SCORER_REGISTRY: dict[str, ScorerFn] = {}


def register_scorer(name: str) -> Callable[[ScorerFn], ScorerFn]:
    def decorator(fn: ScorerFn) -> ScorerFn:
        if name in _SCORER_REGISTRY:
            raise ValueError(f"Duplicate scorer name: {name}")
        _SCORER_REGISTRY[name] = fn
        return fn

    return decorator


@register_scorer("max")
def score_max(values: list[float]) -> float:
    return max(values, default=0.0)


def build_scorer(name: str) -> ScorerFn:
    try:
        return _SCORER_REGISTRY[name]
    except KeyError as err:
        raise KeyError(f"Unknown scorer: {name!r}") from err
```

### Strategy -> `Callable` hoặc `Protocol`

Nếu strategy chỉ có một hành vi, truyền thẳng `Callable[[list[float]], float]` thay vì tạo cả họ class bọc một hàm `execute()`. Nếu cần nhiều method liên kết, nâng cấp lên `Protocol`.

### Singleton -> Module-level instance hoặc DI

Không viết `SingletonMeta` hay ghi đè `__new__`. Nếu chỉ cần một đối tượng chia sẻ cấu hình bất biến, khởi tạo ở tầng composition root (ví dụ `main.py` hoặc app startup) rồi inject vào các service cần dùng.

## 6. `enum.StrEnum` thay Magic Strings

Từ Python 3.11, dùng `enum.StrEnum` để vừa có an toàn kiểu và autocomplete, vừa tương thích tự nhiên với JSON/logging/CLI mà không cần `.value` liên tục:

```python
from enum import StrEnum


class ContentLabel(StrEnum):
    SAFE = "safe"
    VIOLENCE = "violence"
    ADULT = "adult"


def is_restricted(label: ContentLabel) -> bool:
    return label is not ContentLabel.SAFE
```
