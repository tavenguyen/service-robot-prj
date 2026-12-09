# FastAPI, Pydantic v2 & ML Serving

Tài liệu chi tiết về tổ chức service FastAPI phân tầng, cấu hình với `pydantic-settings`, validation bằng Pydantic v2, quản lý vòng đời `lifespan`, bảo vệ inference và chuẩn hóa error contract.

## 1. Bố cục thư mục FastAPI phân tầng

```text
src/classifier_api/
├── __init__.py
├── main.py                  # App factory, lifespan, exception handlers, mount routers
├── core/
│   ├── config.py            # pydantic-settings BaseSettings
│   └── errors.py            # Domain exceptions
├── schemas/
│   └── moderation.py        # Pydantic v2 request/response DTOs
├── services/
│   └── inference.py         # Điều phối inference + Semaphore + timeout
└── api/
    └── v1/
        ├── deps.py          # Annotated[..., Depends(...)]
        └── routers/
            ├── health.py    # /healthz và /readyz
            └── predict.py   # /v1/predict
```

## 2. Cấu hình (`pydantic-settings`) & Schemas (Pydantic v2)

```python
# src/classifier_api/core/config.py
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="CLASSIFIER_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_path: Path = Path("artifacts/model.onnx")
    max_concurrent_inferences: int = Field(default=2, ge=1, le=32)
    inference_timeout_sec: float = Field(default=5.0, gt=0.1, le=60.0)
    risk_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
```

```python
# src/classifier_api/schemas/moderation.py
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PredictRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    video_id: str = Field(min_length=1, max_length=128)
    frame_uris: list[str] = Field(min_length=1, max_length=64)
    threshold_override: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_uris(self) -> "PredictRequest":
        if any(not uri.strip() for uri in self.frame_uris):
            raise ValueError("frame_uris must not contain blank items")
        return self


class PredictResponse(BaseModel):
    model_config = ConfigDict(frozen=True)

    video_id: str
    risk_score: float = Field(ge=0.0, le=1.0)
    flagged: bool
```

## 3. `lifespan`, `app.state`, `Depends` & Probes (`/healthz`, `/readyz`)

- `/healthz`: chỉ xác nhận HTTP server đang sống (`200`), không phụ thuộc model hay DB bên ngoài.
- `/readyz`: kiểm tra `engine` đã nạp xong trên `app.state` và sẵn sàng nhận traffic (`200`), trả `503` nếu chưa sẵn sàng hoặc đang shutdown.

```python
# src/classifier_api/services/inference.py
import asyncio
from collections.abc import Sequence
from typing import Protocol


class ModelUnavailableError(Exception):
    """Raised when inference model is not loaded or ready."""


class InferenceTimedOutError(Exception):
    """Raised when inference exceeds configured deadline."""


class InferenceEngine(Protocol):
    @property
    def is_ready(self) -> bool: ...

    def predict_sync(self, frame_uris: Sequence[str]) -> float: ...


class BoundedInferenceService:
    def __init__(
        self,
        engine: InferenceEngine,
        max_concurrency: int,
        timeout_sec: float,
    ) -> None:
        self._engine = engine
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._timeout_sec = timeout_sec

    @property
    def is_ready(self) -> bool:
        return self._engine.is_ready

    async def predict(self, frame_uris: Sequence[str]) -> float:
        if not self._engine.is_ready:
            raise ModelUnavailableError("Model is not ready")

        try:
            async with asyncio.timeout(self._timeout_sec):
                async with self._semaphore:
                    return await asyncio.to_thread(self._engine.predict_sync, frame_uris)
        except TimeoutError as err:
            raise InferenceTimedOutError("Inference deadline exceeded") from err
```

**Lưu ý vận hành**: `asyncio.timeout` hủy việc `await` coroutine và trả `504` kịp thời cho client, nhưng **không cưỡng chế dừng** OS thread hay CUDA kernel đang chạy bên trong `asyncio.to_thread`. Nếu timeout xảy ra thường xuyên dưới tải cao, cần giới hạn hàng đợi worker riêng hoặc tách inference sang process độc lập (có cơ chế hủy/restart worker) để tránh trượt kiểm soát VRAM.

```python
# src/classifier_api/api/v1/deps.py
from typing import Annotated

from fastapi import Depends, Request

from classifier_api.core.config import Settings
from classifier_api.services.inference import BoundedInferenceService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_service(request: Request) -> BoundedInferenceService:
    return request.app.state.inference_service


SettingsDep = Annotated[Settings, Depends(get_settings)]
ServiceDep = Annotated[BoundedInferenceService, Depends(get_service)]
```

```python
# src/classifier_api/main.py
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from classifier_api.api.v1.deps import ServiceDep, SettingsDep
from classifier_api.core.config import Settings
from classifier_api.schemas.moderation import PredictRequest, PredictResponse
from classifier_api.services.inference import (
    BoundedInferenceService,
    InferenceTimedOutError,
    ModelUnavailableError,
)


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Nạp model/engine thực tế ở adapter; gán vào app.state để dùng chung
        engine = load_engine(cfg.model_path)  # hàm khởi tạo ở adapter
        app.state.settings = cfg
        app.state.inference_service = BoundedInferenceService(
            engine=engine,
            max_concurrency=cfg.max_concurrent_inferences,
            timeout_sec=cfg.inference_timeout_sec,
        )
        try:
            yield
        finally:
            close_engine(engine)

    app = FastAPI(title="ChildSafe Classifier API", lifespan=lifespan)

    @app.exception_handler(ModelUnavailableError)
    async def handle_unavailable(
        _request: Request, exc: ModelUnavailableError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @app.exception_handler(InferenceTimedOutError)
    async def handle_timeout(
        _request: Request, exc: InferenceTimedOutError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            content={"detail": str(exc)},
        )

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz(service: ServiceDep) -> JSONResponse:
        if not service.is_ready:
            return JSONResponse(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                content={"status": "not_ready"},
            )
        return JSONResponse(status_code=status.HTTP_200_OK, content={"status": "ready"})

    @app.post("/v1/predict", response_model=PredictResponse)
    async def predict(
        payload: PredictRequest,
        service: ServiceDep,
        app_settings: SettingsDep,
    ) -> PredictResponse:
        score = await service.predict(payload.frame_uris)
        threshold = (
            payload.threshold_override
            if payload.threshold_override is not None
            else app_settings.risk_threshold
        )
        return PredictResponse(
            video_id=payload.video_id,
            risk_score=score,
            flagged=score >= threshold,
        )

    return app
```

*(Lưu ý: `asyncio.timeout` có sẵn từ Python 3.11+. Khi test bằng `ASGITransport` không chạy lifespan, `dependency_overrides` thay thế trực tiếp `get_service` và `get_settings` nên không phụ thuộc `app.state`.)*

## 4. Quy tắc Error Contract tập trung

- `400 Bad Request`: Tham số hợp lệ về kiểu nhưng vi phạm trạng thái/quy tắc nghiệp vụ cụ thể.
- `422 Unprocessable Entity`: Pydantic tự trả khi payload sai schema, thiếu trường hoặc vi phạm `Field` / `@model_validator`.
- `503 Service Unavailable`: Model chưa nạp xong, GPU worker mất kết nối hoặc DB tạm gián đoạn.
- `504 Gateway Timeout`: Inference vượt ngưỡng `asyncio.timeout`.
- Không bao giờ đưa traceback, đường dẫn filesystem nhạy cảm hoặc chuỗi SQL vào JSON trả về cho client; ghi chi tiết đầy đủ vào structured logger ở phía server.
