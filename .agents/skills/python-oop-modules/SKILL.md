---
name: python-oop-modules
description: >
  Hướng dẫn thiết kế OOP Pythonic và tổ chức modules/packages sạch, dễ bảo trì
  (Python 3.11+): dataclasses, Protocol vs ABC, composition, Dependency
  Injection, lightweight patterns, src/ layout, __init__.py facade và xử lý
  circular imports. Dùng khi thiết kế class mới, tách package/module lớn,
  refactor code mang nặng kiểu Java/over-engineering hoặc chuẩn hóa kiến trúc
  project Python.
---

# Python OOP & Module Architecture

Skill này hướng dẫn cách thiết kế class, interface và cấu trúc package theo phong cách Pythonic: đủ chặt chẽ để mở rộng, nhưng không biến Python thành Java hay over-engineering.

## Phạm vi & Khi nào dùng

### Nên dùng khi

- Thiết kế cấu trúc dữ liệu, entity, value object hoặc thành phần có trạng thái phức tạp.
- Chọn giữa function, module, `dataclass`, `Protocol`, `ABC`, hay `Enum`.
- Tổ chức package với `src/` layout, thiết kế `__init__.py` facade, tách tầng `domain/` - `services/` - `adapters/` và xử lý circular imports.

### Không dùng hoặc cần phối hợp skill khác

- **Viết hàm, generator pipeline, modern typing, decorator, concurrency và stdlib cấp module**: dùng `python-core-idioms`.
- **Rà soát lỗi thường gặp, code smell hoặc review PR**: dùng `python-anti-patterns` và `code-review-excellence`.
- **Đánh giá độ sạch code theo rubric, đặt tên và refactor cục bộ**: dùng `clean-code`.

## 6 nguyên tắc OOP & Module Pythonic

1. **Start Simple**:
   - Bắt đầu bằng hàm thuần và module; chỉ tạo `class` khi có trạng thái đi kèm hành vi gắn chặt hoặc cần polymorphism.
   - Đừng tạo class chỉ chứa một `__init__` và một method `run()` khi một function hoặc closure làm việc gọn hơn.
2. **Value Objects với `@dataclass(frozen=True, slots=True)`**:
   - Dùng `dataclass` bất biến và `slots=True` để giảm RAM, tăng tốc truy cập và tránh gán nhầm thuộc tính lạ.
   - Kiểm tra invariant ngay tại `__post_init__` và chỉ dùng `@property` khi cần thuộc tính tính toán hoặc ràng buộc truy cập có lý do rõ ràng.
3. **Composition over Inheritance**:
   - Ghép các cộng tác viên (encoder, scorer, repository) qua thuộc tính thay vì kế thừa nhiều tầng.
   - Tránh cây kế thừa sâu, diamond inheritance hoặc nhiều mixin chồng chéo làm mờ nguồn gốc method.
4. **Structural Subtyping (`Protocol`) vs Nominal (`ABC`)**:
   - Ưu tiên `typing.Protocol` cho ranh giới dịch vụ và DI để caller không phải kế thừa bắt buộc.
   - Chỉ dùng `abc.ABC` khi các lớp con thực sự cần chia sẻ template method, state chung hoặc ràng buộc kế thừa tường minh.
5. **Lightweight Pythonic Patterns**:
   - Thay Factory/Strategy/Singleton rườm rà kiểu GoF bằng `dict` registry + decorator đăng ký, `Callable` / `Protocol` và Dependency Injection.
6. **Clean Module & Package Boundaries**:
   - Tổ chức theo `src/` layout, giữ `__init__.py` làm public facade mỏng với `__all__` rõ ràng.
   - Duy trì đồ thị phụ thuộc một chiều và truyền dependency qua constructor hoặc tham số thay vì đọc global state ẩn.

## Quy trình 5 bước thiết kế class & tách module/package

1. **Xác định ranh giới và trạng thái thực sự**: Tách dữ liệu bất biến (value object), logic nghiệp vụ thuần (`domain/`) và phần giao tiếp I/O (`adapters/`).
2. **Chọn đúng cấu trúc biểu diễn**: Dùng bảng quyết định bên dưới để chọn function, `dataclass`, `Enum`, `Protocol` hay `class` thường; tránh mặc định tạo class cho mọi thứ.
3. **Định nghĩa hợp đồng và invariant**: Khai báo `Protocol` ở tầng gọi (consumer), kiểm tra invariant ở `__post_init__` và dùng `StrEnum` thay magic string.
4. **Thiết lập đồ thị phụ thuộc một chiều**: Đặt shared types/protocols ở module thấp (`types.py`, `protocols.py`); điều phối ở `services/`; I/O ở `adapters/`.
5. **Đóng gói public API và test ranh giới**: Export danh sách ổn định trong `__init__.py` qua `__all__`, kiểm tra bằng `mypy`/`pyright`, `ruff` và test đơn vị dùng fake triển khai `Protocol`.

## Bảng quyết định nhanh

| Nhu cầu thiết kế | Cấu trúc nên chọn | Lý do chính |
|---|---|---|
| Phép biến đổi không cần giữ state giữa các lần gọi | Function / Module | Đơn giản, dễ test, không boilerplate |
| Nhóm hàm tiện ích cùng domain nhưng không có state chung | Module riêng | Namespace sẵn có trong Python |
| Dữ liệu thuần, cấu hình, DTO, Value Object | `@dataclass(frozen=True, slots=True)` | Tự sinh `__init__`/`__repr__`/`__eq__`, bất biến, nhẹ |
| Tập giá trị hữu hạn có nghĩa nghiệp vụ | `enum.StrEnum` / `Enum` | An toàn kiểu, tránh magic string |
| Object có vòng đời, resource hoặc state thay đổi theo thời gian | Regular `class` (hoặc `dataclass` mutable có kiểm soát) | Kiểm soát mutation và invariant qua method rõ ràng |
| Hợp đồng hành vi cho DI / testability / plugin | `typing.Protocol` | Duck typing có kiểm tra tĩnh, không khóa cây kế thừa |
| Chia sẻ khung thuật toán (Template Method) cho họ lớp gần | `abc.ABC` | Dùng lại implementation chung kèm `@abstractmethod` |

## Guardrails

- **Không tạo global mutable singleton**: Tránh biến global khởi tạo sẵn model/DB client lúc import hoặc pattern `SingletonMeta`; truyền dependency qua tham số/constructor.
- **Không `from pkg import *`**: Làm mờ nguồn gốc symbol, hỏng static analysis và dễ gây xung đột tên.
- **Không che giấu circular import bằng import cục bộ tùy tiện**: Nếu hai module gọi chéo nhau, tách phần chung xuống module thấp hơn trước; chỉ dùng `if TYPE_CHECKING:` cho annotation thuần kiểu.
- **Không viết getter/setter kiểu Java**: Dùng attribute trực tiếp ngay từ đầu; chỉ chuyển sang `@property` khi phát sinh nhu cầu tính toán động hoặc validation lúc gán.
- **Không nạp tài nguyên nặng trong `__init__.py`**: Không tải ML weight, mở kết nối DB hay đọc file lớn ở top-level khi package mới được `import`.
- **Không lặp lại checklist anti-patterns**: Với bẫy thiết kế chung và review code, đối chiếu `.agents/skills/python-anti-patterns/SKILL.md`.

## Dấu hiệu nhận biết Java-ization cần tái cấu trúc

- Thấy module chỉ có 1 class với `__init__` và 1 method (`execute` / `run`): rút gọn thành function hoặc module.
- Thấy interface `IXxx` + `XxxImpl` chỉ có đúng 1 implementation và không dùng để test: xóa tầng trừu tượng thừa hoặc thay bằng `Protocol` ở nơi thực sự cần thay thế.
- Thấy file `models.py` hoặc `utils.py` phình to hàng nghìn dòng: tách theo domain capability hoặc theo tầng `domain/` - `services/` - `adapters/`.

### Mẫu tổng hợp nhanh (`Protocol` + `dataclass` + DI)

```python
from dataclasses import dataclass
from typing import Protocol


class TextScorer(Protocol):
    def score(self, text: str) -> float: ...


@dataclass(frozen=True, slots=True)
class ReviewResult:
    score: float
    blocked: bool


class ContentModerator:
    def __init__(self, scorer: TextScorer, threshold: float = 0.7) -> None:
        self._scorer = scorer
        self._threshold = threshold

    def evaluate(self, text: str) -> ReviewResult:
        value = self._scorer.score(text)
        return ReviewResult(score=value, blocked=value >= self._threshold)
```

## Checklist xác minh nhanh

- [ ] Mỗi `class` đều có lý do tồn tại rõ ràng (state + behavior gắn chặt hoặc polymorphism); không có "class một method".
- [ ] Value object dùng `@dataclass(frozen=True, slots=True)` và kiểm tra invariant trong `__post_init__`.
- [ ] Phụ thuộc I/O được trừu tượng hóa qua `Protocol` và inject từ bên ngoài (không hardcode bên trong `domain/`/`services/`).
- [ ] `src/` layout sạch, `__init__.py` không có side-effect nặng và có `__all__` cho public API.
- [ ] Chạy kiểm tra tĩnh và unit test:

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest -q
```

## Tài liệu tham chiếu

- [references/oop-patterns.md](references/oop-patterns.md): Chi tiết `dataclass` bất biến + invariant, encapsulation Pythonic, `Protocol` vs `ABC`, composition & DI (ví dụ Pipeline/Scorer), lightweight replacements cho GoF và `StrEnum`.
- [references/module-architecture.md](references/module-architecture.md): Chuẩn `src/` layout, thiết kế `__init__.py` và `__all__`, phân tầng `domain/` - `services/` - `adapters/`, xử lý circular imports, relative vs absolute imports và bố cục test.
