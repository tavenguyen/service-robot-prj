# Typer CLI, SQLAlchemy 2.0 Async & FastAPI Testing

Tài liệu hướng dẫn xây dựng CLI bằng Typer, truy vấn DB bất đồng bộ với SQLAlchemy 2.0 và viết test API với `pytest` + `httpx.AsyncClient`.

## 1. Typer cho CLI Scripts (Train / Eval / Audit)

- Dùng `Annotated[Type, typer.Option(...)]` để khai báo mô tả, ràng buộc `Path` (`exists=True`, `file_okay=True`, `dir_okay=False`) ngay tại lớp CLI.
- Giữ command handler mỏng: chỉ validate tham số, gọi hàm trong `services/`, định dạng output và trả exit code tường minh qua `typer.Exit(code=...)`.

```python
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)


def run_manifest_audit(manifest_path: Path, min_positives: int) -> int:
    """Service function thuần, trả về số blocker phát hiện được."""
    _ = (manifest_path, min_positives)
    return 0


@app.command("audit")
def audit_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest",
            "-m",
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Đường dẫn file manifest JSONL.",
        ),
    ],
    min_positives: Annotated[
        int,
        typer.Option("--min-positives", min=1, help="Số mẫu dương tối thiểu mỗi nhãn."),
    ] = 10,
) -> None:
    blockers = run_manifest_audit(manifest_path=manifest, min_positives=min_positives)
    if blockers > 0:
        typer.echo(f"Audit failed with {blockers} blockers.", err=True)
        raise typer.Exit(code=2)
    typer.echo("Audit passed.")


if __name__ == "__main__":
    app()
```

## 2. SQLAlchemy 2.0 Async & Tránh N+1 Query

- Khởi tạo `AsyncEngine` một lần ở tầng `lifespan` và đóng qua `await engine.dispose()` khi shutdown.
- Cấu hình `async_sessionmaker(engine, expire_on_commit=False)` để thuộc tính object vẫn đọc được sau `commit()` trong môi trường async mà không kích hoạt lazy load ngầm (gây `MissingGreenlet`).
- Trong quan hệ 1-N / N-N, dùng `selectinload(...)` (hoặc `joinedload`) để tải sẵn quan hệ trong 1–2 query thay vì N+1 query.

```python
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import ForeignKey, String, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, selectinload


class Base(DeclarativeBase):
    pass


class VideoItem(Base):
    __tablename__ = "video_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    external_id: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    predictions: Mapped[list["PredictionLog"]] = relationship(back_populates="video")


class PredictionLog(Base):
    __tablename__ = "prediction_logs"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("video_items.id"))
    label: Mapped[str] = mapped_column(String(64))
    video: Mapped[VideoItem] = relationship(back_populates="predictions")


def build_session_maker(database_url: str) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(database_url, pool_pre_ping=True)
    session_maker = async_sessionmaker(engine, expire_on_commit=False)
    return engine, session_maker


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    session_maker: async_sessionmaker[AsyncSession] = request.app.state.session_maker
    async with session_maker() as session:
        try:
            yield session
        except BaseException:
            await session.rollback()
            raise


SessionDep = Annotated[AsyncSession, Depends(get_session)]


async def fetch_videos_with_logs(
    session: AsyncSession,
    limit: int = 50,
) -> list[VideoItem]:
    stmt = (
        select(VideoItem)
        .options(selectinload(VideoItem.predictions))
        .order_by(VideoItem.id.desc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    return list(result.scalars().all())
```

Lưu ý: Không giữ `AsyncSession` mở xuyên suốt thời gian chạy ML inference trên GPU/CPU; đọc dữ liệu cần thiết, thoát block DB rồi mới suy luận.

## 3. Testing FastAPI với `pytest` & `httpx.AsyncClient`

Sử dụng `httpx.ASGITransport(app=app)` (API chuẩn của `httpx` mới; `AsyncClient(app=app)` đã bị gỡ). Kết hợp `app.dependency_overrides` để thay thế model/DB thật bằng fake nhanh và luôn clear overrides trong `finally` hoặc teardown fixture.

```python
from collections.abc import Sequence
from pathlib import Path
import time

import httpx
import pytest

from classifier_api.api.v1.deps import get_service, get_settings
from classifier_api.core.config import Settings
from classifier_api.main import create_app
from classifier_api.services.inference import BoundedInferenceService


class FakeEngine:
    def __init__(self, score: float = 0.85, ready: bool = True, delay: float = 0.0) -> None:
        self._score = score
        self._ready = ready
        self._delay = delay

    @property
    def is_ready(self) -> bool:
        return self._ready

    def predict_sync(self, frame_uris: Sequence[str]) -> float:
        if self._delay > 0:
            time.sleep(self._delay)
        _ = frame_uris
        return self._score


@pytest.fixture()
def test_settings() -> Settings:
    return Settings(
        model_path=Path("unused.onnx"),
        max_concurrent_inferences=2,
        inference_timeout_sec=0.2,
        risk_threshold=0.7,
    )


@pytest.mark.anyio
async def test_predict_happy_and_error_paths(test_settings: Settings) -> None:
    app = create_app(test_settings)
    transport = httpx.ASGITransport(app=app)

    # 1. Happy path -> 200
    ready_service = BoundedInferenceService(FakeEngine(score=0.85), max_concurrency=2, timeout_sec=0.5)
    app.dependency_overrides[get_service] = lambda: ready_service
    app.dependency_overrides[get_settings] = lambda: test_settings
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/predict",
                json={"video_id": "vid_01", "frame_uris": ["s3://bucket/f1.jpg"]},
            )
            assert resp.status_code == 200
            assert resp.json()["flagged"] is True

            # 2. Validation error -> 422
            bad_resp = await client.post(
                "/v1/predict",
                json={"video_id": "vid_01", "frame_uris": []},
            )
            assert bad_resp.status_code == 422

        # 3. Model chưa sẵn sàng -> 503
        unready_service = BoundedInferenceService(FakeEngine(ready=False), max_concurrency=2, timeout_sec=0.5)
        app.dependency_overrides[get_service] = lambda: unready_service
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp_503 = await client.post(
                "/v1/predict",
                json={"video_id": "vid_01", "frame_uris": ["s3://bucket/f1.jpg"]},
            )
            assert resp_503.status_code == 503

        # 4. Inference timeout -> 504
        slow_service = BoundedInferenceService(FakeEngine(delay=0.5), max_concurrency=2, timeout_sec=0.1)
        app.dependency_overrides[get_service] = lambda: slow_service
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp_504 = await client.post(
                "/v1/predict",
                json={"video_id": "vid_01", "frame_uris": ["s3://bucket/f1.jpg"]},
            )
            assert resp_504.status_code == 504
    finally:
        app.dependency_overrides.clear()
```

### Checklist test CLI nhanh với `CliRunner`

```python
from typer.testing import CliRunner

runner = CliRunner()
result = runner.invoke(app, ["audit", "--manifest", str(manifest_file)])
assert result.exit_code == 0
```
