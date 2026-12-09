---
name: python-frameworks
description: >
  Hướng dẫn xây dựng ứng dụng với các Python Frameworks hiện đại cho Backend
  API, ML Serving, CLI và Database/Testing (FastAPI, Pydantic v2,
  pydantic-settings, Typer, SQLAlchemy 2.0 async, pytest và httpx). Dùng khi
  dựng API service, bọc ML inference qua HTTP, viết CLI train/eval/audit hoặc
  viết integration test bất đồng bộ.
---

# Python Frameworks (API, ML Serving, CLI & DB)

Skill này cung cấp chuẩn mực triển khai các framework Python hiện đại: FastAPI, Pydantic v2, `pydantic-settings`, Typer, SQLAlchemy 2.0 async và `pytest`/`httpx`.

## Phạm vi & Khi nào dùng

### Nên dùng khi

- Xây dựng HTTP API, microservice hoặc ML serving endpoint bằng FastAPI + Pydantic v2.
- Quản lý cấu hình ứng dụng theo môi trường bằng `pydantic-settings`.
- Tạo CLI công cụ nội bộ (train, evaluate, dataset audit) bằng Typer.
- Kết nối cơ sở dữ liệu bất đồng bộ với SQLAlchemy 2.0 và viết test API bằng `pytest` + `httpx`.

### Không dùng hoặc cần phối hợp skill khác

- **Viết logic Core Python, generator, concurrency cơ bản**: dùng `python-core-idioms`.
- **Tách tầng `domain/` - `services/` - `adapters/`, `Protocol` và `src/` layout**: dùng `python-oop-modules`.
- **Tối ưu tensor, PyTorch/ONNX inference nội tại và data loader ML**: dùng `python-ml-libraries`.
- **Rà soát lỗi cấu hình, retry kép, lộ ORM model ra API**: dùng `python-anti-patterns`.

## Chọn framework theo bài toán

| Bài toán | Lựa chọn ưu tiên | Ghi chú |
|---|---|---|
| **API hiệu năng cao, ML serving, OpenAPI tự động** | **FastAPI** (+ Pydantic v2) | Nhẹ, async-first, ecosystem rộng, DI gọn |
| **API cần kiến trúc controller/plugin chặt kiểu enterprise** | **Litestar** | Tương tự FastAPI nhưng theo hướng OOP/class-based controller |
| **Web app đầy đủ Admin, Auth, ORM tích hợp sẵn** | **Django** (+ DRF / Django Ninja) | Hợp với hệ thống CRUD/backoffice hơn là ML microservice mỏng |
| **CLI script (train, eval, audit, migration)** | **Typer** | Dựa trên type hints, tích hợp tốt với `Annotated` và `Path` |
| **ORM & truy vấn SQL bất đồng bộ chuẩn 2.0** | **SQLAlchemy 2.0** (`asyncio`) | Hỗ trợ `Mapped`, `select()`, `async_sessionmaker`, `selectinload` |

## 6 nguyên tắc cốt lõi khi dùng Python Frameworks

1. **Schema-First & Tách biệt DTO khỏi Domain/ORM**:
   - Request/Response schema dùng Pydantic v2 `BaseModel` với `ConfigDict(frozen=True, extra="forbid")`; không trả trực tiếp ORM model hay domain entity thô ra HTTP boundary.
2. **Lifespan cho tài nguyên sống dài**:
   - Dùng `@asynccontextmanager` `lifespan` nạp ML model, `AsyncEngine` hay HTTP client vào `app.state` khi khởi động và đóng sạch khi shutdown; không dùng `@app.on_event` đã deprecated.
3. **Async Discipline & Offloading tác vụ nặng**:
   - Không chạy inference PyTorch/ONNX, giải mã video hay file I/O lớn trực tiếp trên event loop.
   - Bọc bằng `asyncio.to_thread` kết hợp `asyncio.Semaphore` (giới hạn VRAM/RAM) và `asyncio.timeout` (tránh treo request), hoặc đẩy sang worker queue nếu thời gian xử lý dài.
4. **Dependency Injection với `Annotated[..., Depends(...)]`**:
   - Khai báo alias kiểu `EngineDep = Annotated[InferenceEngine, Depends(get_engine)]` để router gọn và dễ thay thế bằng fake qua `app.dependency_overrides` khi test.
5. **Typed Settings với `pydantic-settings`**:
   - Gom toàn bộ biến môi trường, đường dẫn model và ngưỡng cấu hình vào `BaseSettings` (`SettingsConfigDict`); không hardcode secret hay đọc `os.getenv` rải rác.
6. **Error Contract & Readiness Probes**:
   - Tách `/healthz` (liveness: tiến trình còn sống) và `/readyz` (readiness: chỉ trả `200` khi model/DB đã sẵn sàng, ngược lại `503`).
   - Ánh xạ `DomainError` sang HTTP status code bằng exception handler tập trung, không làm lộ stack trace nội bộ.

## Quy trình 5 bước dựng dịch vụ API / CLI mới

1. **Định nghĩa cấu hình và schema biên**: Tạo `Settings(BaseSettings)` và các Pydantic v2 request/response DTO; tách biệt hoàn toàn với `domain/`.
2. **Xây dựng tầng dịch vụ thuần**: Đặt logic nghiệp vụ và `Protocol` trong `services/` / `domain/` để chạy độc lập không cần FastAPI hay Typer.
3. **Nối vòng đời và DI**: Khởi tạo resource sống dài trong `lifespan` (`app.state`), viết dependency lấy từ `request.app.state` hoặc `async_sessionmaker`.
4. **Thiết lập bảo vệ tải và error contract**: Áp dụng `Semaphore` + `asyncio.timeout` + `to_thread` cho inference; cài exception handler tập trung và cặp probe `/healthz`, `/readyz`.
5. **Kiểm thử hợp đồng API/CLI**: Dùng `pytest` + `httpx.AsyncClient(transport=ASGITransport(app=app))` với `app.dependency_overrides` (nhớ clear sau mỗi test) và `typer.testing.CliRunner` cho CLI.

## Guardrails

- **Không dùng API Pydantic v1**: Không viết `class Config:`, `.dict()`, `.parse_obj()`, `@validator`; luôn dùng `ConfigDict`, `model_dump()`, `model_validate()`, `@field_validator`/`@model_validator`.
- **Không dùng API cũ của FastAPI/`httpx`**: Không dùng `@app.on_event("startup")` hay `httpx.AsyncClient(app=app)`; dùng `lifespan` và `ASGITransport(app=app)`.
- **Không nhồi business logic vào router hoặc Typer command**: Router và CLI handler chỉ làm nhiệm vụ parse/validate input, gọi `services/` và ánh xạ output/exit code.
- **Không để N+1 query hoặc giữ DB session mở khi chạy inference nặng**: Tải dữ liệu bằng `selectinload` và kết thúc/tách phạm vi transaction DB trước khi gọi tác vụ AI lâu.
- **Không quên xóa `app.dependency_overrides`**: Luôn gọi `app.dependency_overrides.clear()` trong `finally` hoặc teardown của fixture để tránh rò rỉ mock sang test khác.
- **Không lặp lại checklist anti-patterns**: Với bẫy retry kép, hardcode config hay lộ ORM model, đối chiếu thêm `.agents/skills/python-anti-patterns/SKILL.md`.

### Mẫu tổng hợp nhanh (FastAPI `lifespan` + `Annotated` DI + Pydantic v2)

```python
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict


class PredictIn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    text: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.ready = True
    yield
    app.state.ready = False


def get_ready(request: Request) -> bool:
    return bool(request.app.state.ready)


app = FastAPI(lifespan=lifespan)


@app.get("/readyz")
async def readyz(ready: Annotated[bool, Depends(get_ready)]) -> dict[str, bool]:
    if not ready:
        raise HTTPException(status_code=503, detail="not_ready")
    return {"ready": True}
```

## Checklist xác minh nhanh

- [ ] Toàn bộ schema dùng Pydantic v2 (`ConfigDict`, `model_dump`, `Field`), không có ORM model lọt ra response.
- [ ] `lifespan` nạp và giải phóng sạch model/DB engine; `/healthz` và `/readyz` hoạt động đúng trạng thái.
- [ ] Endpoint inference có giới hạn concurrency (`Semaphore`), timeout (`asyncio.timeout`) và chạy off-loop (`to_thread` hoặc worker).
- [ ] Test chạy qua `ASGITransport` với fake dependency, cover đủ `200`, `422`, `503`, `504`:

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest -q
```

## Tài liệu tham chiếu

- [references/fastapi-ml-serving.md](references/fastapi-ml-serving.md): Cấu trúc thư mục FastAPI phân tầng, `pydantic-settings`, Pydantic v2 schemas, `lifespan` + `app.state` + `/healthz`/`/readyz`, bảo vệ inference (`Semaphore` + `timeout` + `to_thread`) và exception handler tập trung.
- [references/cli-db-and-testing.md](references/cli-db-and-testing.md): Typer CLI chuẩn (`Annotated`, validate `Path`, tách `services/`), SQLAlchemy 2.0 Async (`create_async_engine`, `async_sessionmaker`, `selectinload`), và test FastAPI với `pytest` + `httpx.ASGITransport` + `dependency_overrides`.
