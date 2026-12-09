# PyTorch 2.x Training, Masked Losses & Safe Checkpointing

Tài liệu chi tiết về seeding tái lập, AMP training step chuẩn PyTorch 2.x, masked multi-label loss cho dữ liệu thiếu nhãn (`unknown`/`pending`), MIL Top-K pooling và lưu/nạp checkpoint an toàn.

## 1. Reproducible Seeding cho PyTorch & `DataLoader`

```python
import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    _ = worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloader_generator(seed: int = 42) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
```

Khi khởi tạo `DataLoader`, truyền cả `worker_init_fn=seed_worker` và `generator=make_dataloader_generator(seed)`.

## 2. Modern PyTorch 2.x AMP Training Step & Gradient Accumulation

- Dùng `torch.amp.autocast` và `torch.amp.GradScaler("cuda", enabled=...)` thay cho `torch.cuda.amp` cũ.
- **Quy tắc `GradScaler`**: Chỉ bật `GradScaler` khi dùng `torch.float16` trên CUDA; khi dùng `torch.bfloat16` hoặc CPU phải để `enabled=False`.
- Luôn gọi `scaler.unscale_(optimizer)` **trước** `clip_grad_norm_` để ngưỡng cắt gradient tính trên đúng thang đo thật.

```python
from collections.abc import Iterable

import torch
import torch.nn as nn


def _step_optimizer(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    max_grad_norm: float,
) -> None:
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)


def train_one_epoch(
    model: nn.Module,
    dataloader: Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    amp_dtype: torch.dtype = torch.float16,
    grad_accum_steps: int = 1,
    max_grad_norm: float = 1.0,
) -> float:
    if grad_accum_steps < 1:
        raise ValueError("grad_accum_steps must be >= 1")

    use_amp = device.type == "cuda" and amp_dtype in (torch.float16, torch.bfloat16)
    use_scaler = device.type == "cuda" and amp_dtype == torch.float16
    grad_scaler = (
        scaler
        if scaler is not None
        else torch.amp.GradScaler(device.type, enabled=use_scaler)
    )

    model.train()
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    steps = 0
    pending_grads = False

    for step_idx, (inputs, targets, valid_mask) in enumerate(dataloader):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(inputs)
            raw_loss = masked_bce_with_logits(logits, targets, valid_mask)
            scaled_loss = raw_loss / grad_accum_steps

        grad_scaler.scale(scaled_loss).backward()
        total_loss += float(raw_loss.detach().item())
        steps += 1
        pending_grads = True

        if (step_idx + 1) % grad_accum_steps == 0:
            _step_optimizer(model, optimizer, grad_scaler, max_grad_norm)
            pending_grads = False

    if pending_grads:
        _step_optimizer(model, optimizer, grad_scaler, max_grad_norm)

    return total_loss / max(steps, 1)
```

## 3. Masked Multi-Label BCE Loss & MIL Top-K Pooling

### `masked_bce_with_logits` (tách biệt nhãn `unknown`/`pending` với `0`)

- Phải dùng `F.binary_cross_entropy_with_logits(..., reduction="none")` trực tiếp trên **logits** (không qua `Sigmoid` trước để giữ ổn định số học log-sum-exp).
- Thay thế giá trị ở vị trí bị mask bằng `0.0` trước khi tính loss (`torch.where`) để tránh `0.0 * NaN == NaN` nếu `targets` chứa `NaN` tại nhãn `unknown`.
- Kiểm tra `valid_mask.any()` và chia cho `valid_mask.sum().clamp_min(1.0)` để tránh `0/0 -> NaN`.

```python
import math

import torch
import torch.nn.functional as F


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    if logits.shape != targets.shape or logits.shape != valid_mask.shape:
        raise ValueError(
            f"Shape mismatch: logits={logits.shape}, targets={targets.shape}, mask={valid_mask.shape}"
        )

    mask_bool = valid_mask.to(dtype=torch.bool)
    if not mask_bool.any():
        return logits.sum() * 0.0

    safe_targets = torch.where(mask_bool, targets.to(dtype=logits.dtype), 0.0)
    per_elem = F.binary_cross_entropy_with_logits(
        logits,
        safe_targets,
        pos_weight=pos_weight,
        reduction="none",
    )
    masked = per_elem * mask_bool.to(dtype=logits.dtype)
    return masked.sum() / mask_bool.sum().to(dtype=logits.dtype).clamp_min(1.0)
```

### `mil_topk_pooling` cho Multiple Instance Learning (Video-level từ các Window)

```python
def mil_topk_pooling(
    instance_logits: torch.Tensor,
    k_ratio: float = 0.2,
    min_k: int = 1,
) -> torch.Tensor:
    """Gom instance logits shape (B, T, C) thành bag logits shape (B, C)."""
    if instance_logits.ndim != 3:
        raise ValueError(f"Expected 3D tensor (B, T, C), got {instance_logits.shape}")
    if not 0.0 < k_ratio <= 1.0:
        raise ValueError(f"k_ratio must be in (0, 1], got {k_ratio}")

    num_instances = instance_logits.shape[1]
    if num_instances == 0:
        raise ValueError("Bag must contain at least 1 instance")

    k = max(min_k, min(num_instances, math.ceil(num_instances * k_ratio)))
    topk_vals, _ = torch.topk(instance_logits, k=k, dim=1)
    return topk_vals.mean(dim=1)
```

## 4. Safe Checkpointing & Inference

- Chỉ lưu các kiểu dữ liệu nguyên thủy trong `config` (`dict[str, int | float | str | bool]`) hoặc lưu riêng weights bằng `safetensors.torch.save_file` để tương thích hoàn toàn với `weights_only=True`.
- Khi nạp checkpoint PyTorch: luôn truyền `weights_only=True` và `map_location=device`.
- Khi chạy đánh giá hoặc suy luận: luôn kết hợp `model.eval()` và `with torch.inference_mode():`.

```python
from pathlib import Path
from typing import Any


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    config: dict[str, int | float | str | bool],
    scaler: torch.amp.GradScaler | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "config": config,
    }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    torch.save(payload, path)


def load_weights_safe(model: nn.Module, path: Path, device: torch.device) -> dict[str, Any]:
    checkpoint: dict[str, Any] = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return checkpoint


@torch.inference_mode()
def predict_probs(model: nn.Module, inputs: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    logits = model(inputs.to(device))
    return torch.sigmoid(logits).cpu()
```
