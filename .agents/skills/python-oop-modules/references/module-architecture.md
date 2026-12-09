# Module & Package Architecture

Tài liệu hướng dẫn tổ chức package Python theo `src/` layout, kiểm soát public API qua `__init__.py`, phân tầng phụ thuộc sạch và xử lý circular imports triệt để.

## 1. Cấu trúc `src/` Layout chuẩn

```text
my-project/
├── pyproject.toml
├── src/
│   └── content_guard/
│       ├── __init__.py          # Public facade mỏng + __all__
│       ├── py.typed             # Đánh dấu package hỗ trợ type checking (PEP 561)
│       ├── domain/              # Pure types, value objects, domain exceptions
│       │   ├── __init__.py
│       │   ├── models.py
│       │   └── protocols.py
│       ├── services/            # Use cases, điều phối nghiệp vụ qua Protocol
│       │   ├── __init__.py
│       │   └── moderation.py
│       ├── adapters/            # I/O: file, HTTP, DB, model inference wrappers
│       │   ├── __init__.py
│       │   └── onnx_encoder.py
│       └── cli.py               # Entrypoint / composition root nối adapters -> services
└── tests/
    ├── unit/
    │   └── test_moderation.py
    └── integration/
        └── test_cli.py
```

**Vì sao ưu tiên `src/` layout thay vì đặt package trực tiếp ở root?**
- Khi chạy `pytest`, nếu package nằm ở root, Python thường import trực tiếp thư mục nguồn trên disk thay vì bản đã cài vào virtualenv; điều này dễ che khuất lỗi thiếu file trong build/packaging hoặc sai `pyproject.toml`.
- `src/` layout buộc test chạy qua bản cài đặt editable (`uv sync` / `pip install -e .`), phản ánh đúng môi trường phát hành.

## 2. Thiết kế `__init__.py` và `__all__`

`__init__.py` đóng vai trò **public facade**, không phải nơi chứa toàn bộ logic hay thực thi khởi tạo nặng.

```python
"""Public API for content_guard."""

from content_guard.domain.models import ContentLabel, ModerationDecision
from content_guard.services.moderation import ModerationService

__all__ = [
    "ContentLabel",
    "ModerationDecision",
    "ModerationService",
]
```

Nguyên tắc giữ `__init__.py` sạch:
- Chỉ re-export các symbol ổn định thuộc public API và khai báo `__all__` tường minh.
- Không đọc file cấu hình lớn, không tạo kết nối DB, không nạp ML weight ở top-level khi module mới được import; việc import package phải tức thì và không tạo side-effect.
- Tránh đặt tên file hoặc symbol nội bộ trùng với stdlib (`email.py`, `logging.py`, `types.py` ở top-level root ngoài package).

## 3. Phân tầng phụ thuộc một chiều (Layered / Hexagonal nhẹ)

Chiều phụ thuộc hợp lệ luôn hướng vào lõi thuần:

```text
cli.py / api.py  (Composition Root)
       │
       ├──▶ adapters/  (I/O, FFmpeg, Torch/ONNX, HTTP, DB)
       │        │
       │        ▼
       ├──▶ services/  (Use cases, orchestration)
       │        │
       │        ▼
       └──▶ domain/    (Models, StrEnum, DomainError, Protocols)
```

Quy tắc ranh giới:
- `domain/` chỉ import stdlib (và tối đa thư viện typing/validation thuần nếu đã chọn làm lõi); **tuyệt đối không** import `services/` hay `adapters/`.
- `services/` chỉ phụ thuộc `domain/` (và các `Protocol` do `domain/` hoặc chính `services/` định nghĩa); **không** import trực tiếp driver DB hay model wrapper trong `adapters/`.
- `adapters/` triển khai các `Protocol` của `domain/`/`services/`.
- `cli.py` hoặc `app.py` (composition root) là nơi duy nhất lắp ráp `adapters/` vào `services/`.

## 4. Phân tích và xử lý Circular Imports

Circular import xảy ra khi `module_a` import `module_b` và `module_b` lại import `module_a` ở top-level trong lúc module chưa khởi tạo xong.

### Cách xử lý theo thứ tự ưu tiên

1. **Tách phần dùng chung xuống tầng thấp hơn (đúng gốc rễ)**:
   Nếu `services/a.py` và `services/b.py` dùng chung `SampleRecord` hoặc `EncoderProtocol`, đưa chúng vào `domain/models.py` hoặc `domain/protocols.py` để cả hai module đều phụ thuộc một chiều xuống `domain/`.
2. **Đảo chiều phụ thuộc bằng `Protocol` / Callback**:
   Thay vì `domain` import `adapters` để gọi một hàm phụ, định nghĩa `Protocol` trong `domain` và truyền implementation từ ngoài vào.
3. **Dùng `if TYPE_CHECKING:` cho import chỉ phục vụ type hint**:
   Khi hai class tham chiếu chéo nhau thuần túy ở type annotation (không cần gọi ở runtime), đặt import trong `if TYPE_CHECKING:` và bật `from __future__ import annotations` ở đầu file (hoặc đặt tên kiểu trong dấu nháy) để tránh `NameError` lúc runtime.

```python
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from content_guard.services.moderation import AuditLogger


class ModerationJob:
    def __init__(self, logger: AuditLogger) -> None:
        self._logger = logger
```

**Cảnh báo**: Không nhét `import ...` vào giữa hàm chỉ để né lỗi vòng lặp khi đồ thị phụ thuộc đang rối; đó là dấu hiệu cần tách module lại theo bước 1 hoặc 2.

## 5. Relative vs Absolute Imports & Cấu trúc Test

### Relative vs Absolute Imports

- **Bên ngoài package** (trong `tests/`, `scripts/`, hoặc code caller): luôn dùng **absolute import** (`from content_guard.domain.models import ContentLabel`).
- **Bên trong package**: ưu tiên **absolute import** nhất quán trong toàn repo (dễ search/refactor), hoặc dùng **relative import ngắn một cấp** (`.models`, `.protocols`) trong cùng subpackage; tránh relative import lội ngược nhiều cấp (`from ...domain.models import ...`) vì khó đọc khi di chuyển file.

### Cấu trúc Test song song

- Chia `tests/unit/` (test `domain/` và `services/` với fake implementing `Protocol`, chạy cực nhanh không cần I/O hay GPU) và `tests/integration/` (test `adapters/` và `cli.py` với dữ liệu thật/temp dir `tmp_path` của `pytest`).
- Không cần test mọi private helper `_helper` riêng lẻ; test hành vi public API của từng module và ranh giới hợp đồng `Protocol`.
