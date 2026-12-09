---
name: python-ml-libraries
description: >
  Hướng dẫn sử dụng các thư viện Machine Learning & Deep Learning trong Python
  (PyTorch 2.x, Scikit-learn, Hugging Face transformers/accelerate/safetensors,
  faster-whisper và ONNX Runtime) để huấn luyện, đánh giá trên dữ liệu mất cân
  bằng/đa nhãn và tối ưu suy luận an toàn, bao gồm bẫy Transformer (mask
  polarity, cross-modal attention, SDPA/BF16, AdamW param groups). Dùng khi xây
  dựng training loop, custom loss/pooling, fine-tuning Transformer, evaluation
  hoặc inference pipeline.
---

# Python ML & Deep Learning Libraries

Skill này quy chuẩn kỹ thuật huấn luyện, đánh giá và suy luận an toàn với PyTorch 2.x, Scikit-learn, Hugging Face, `faster-whisper` và ONNX Runtime.

## Phạm vi & Khi nào dùng

### Nên dùng khi

- Viết training/evaluation loop PyTorch 2.x với AMP, gradient accumulation và masked multi-label loss.
- Xây dựng pipeline tiền xử lý + cross-validation không rò rỉ dữ liệu bằng Scikit-learn.
- Tính metric trên tập mất cân bằng (Macro PR-AUC, F-beta) và hiệu chuẩn ngưỡng quyết định trên `val`.
- Tích hợp mô hình Hugging Face (`safetensors`), `faster-whisper` hoặc ONNX Runtime để suy luận ổn định.
- Fine-tuning và tích hợp Transformer (encoder, decoder, VideoMAE/MulT cross-modal attention).

### Không dùng hoặc cần phối hợp skill khác

- **Kiểm tra manifest huấn luyện đa nhãn của dự án** (`pending` vs `active`, thiếu mẫu dương, rò rỉ `video_id`): chạy `dataset-audit` trước khi train.
- **EDA, Polars/DuckDB, Matplotlib OO API và tiền xử lý bảng**: dùng `python-data-science`.
- **Bọc model thành HTTP API / CLI**: dùng `python-frameworks`; **tách `Protocol`/DI cho wrapper**: dùng `python-oop-modules`.

## Chọn thư viện theo bài toán

| Bài toán | Thư viện ưu tiên | Ghi chú |
|---|---|---|
| Dữ liệu bảng, baseline cổ điển, calibration, pipeline feature | **Scikit-learn** (`Pipeline`, `ColumnTransformer`) | Chống leakage tốt, có sẵn `StratifiedGroupKFold` |
| Dữ liệu bảng lớn cần tốc độ cao | **LightGBM** / **XGBoost** | Hỗ trợ xử lý missing tự nhiên, trọng số lớp |
| Deep learning đa phương thức, custom loss / MIL pooling | **PyTorch 2.x** (`torch.amp`, `inference_mode`) | Kiểm soát hoàn toàn tensor, GPU và gradient |
| Pretrained transformer (text/audio/vision) | **Hugging Face** (`transformers`, `accelerate`, `safetensors`) | Luôn pin `revision`, ưu tiên `safetensors` |
| Tối ưu suy luận ASR và model export | **faster-whisper** / **ONNX Runtime** | Giảm VRAM và độ trễ phục vụ so với PyTorch thô |

## 6 nguyên tắc cốt lõi ML Engineering

1. **Reproducibility & Deterministic Seeding**:
   - Seed đồng bộ `random`, `numpy`, `torch` (CPU + CUDA), cài `worker_init_fn` + `torch.Generator` cho `DataLoader`, và lưu kèm `config` + `seed` + metric theo từng run.
2. **Anti-Leakage Pipelines & Grouped Splits**:
   - Mọi bước `fit`/`transform` (scaler, imputer, encoder) phải nằm trong `sklearn.pipeline.Pipeline`; chia fold bằng `StratifiedGroupKFold` theo `video_id` hoặc entity ID.
3. **Explicit Tensor Contracts & Numerically Stable Losses**:
   - Khẳng định `shape`, `dtype`, `device` ở ranh giới module; luôn truyền **logits** thô vào `F.binary_cross_entropy_with_logits(..., reduction="none")` rồi nhân `valid_mask` (không dùng `Sigmoid` + `BCELoss`).
4. **Modern PyTorch 2.x Training Discipline**:
   - Dùng `torch.amp.autocast` và `torch.amp.GradScaler("cuda", enabled=use_fp16)` (không bật `GradScaler` cho `bfloat16`); gọi `optimizer.zero_grad(set_to_none=True)` và `scaler.unscale_(optimizer)` trước `clip_grad_norm_`.
   - Phân tách rõ `model.train()` khi huấn luyện với `model.eval()` + `with torch.inference_mode():` khi đánh giá/suy luận.
5. **Imbalanced Metrics & Threshold Calibration**:
   - Trên dữ liệu mất cân bằng, ưu tiên **Macro PR-AUC** và **Macro F-beta** (ví dụ `F2` khi ưu tiên recall/giảm False Negative); không chỉ nhìn Accuracy hay ROC-AUC.
   - Chốt ngưỡng phân loại trên tập `val`, rồi đánh giá đúng một lần trên `test`.
6. **Safe Artifacts & Fast Serving**:
   - Lưu/nạp trọng số bằng `safetensors` hoặc `torch.load(..., weights_only=True)` (với metadata chỉ gồm kiểu nguyên thủy); không nạp checkpoint `pickle` từ nguồn không tin cậy.
   - Khởi tạo session/model một lần, warmup nếu cần, dùng `torch.inference_mode()` và batching phù hợp.

## Quy trình 5 bước xây dựng & huấn luyện pipeline ML

1. **Kiểm tra dữ liệu & chia split theo group**: Chạy `dataset-audit`, xác nhận zero overlap theo `video_id` giữa `train`/`val`/`test`.
2. **Thiết lập seed và hợp đồng tensor/feature**: Cài `seed_everything(seed)`, bọc preprocessing vào `Pipeline` (tabular) hoặc `Dataset`/`DataLoader` có `worker_init_fn` (deep learning).
3. **Huấn luyện với AMP & loss có mask**: Tính `masked_bce_with_logits` bỏ qua nhãn `unknown`/`pending`, thực hiện `unscale_` trước `clip_grad_norm_` và lưu checkpoint an toàn (`safetensors` / `weights_only=True`).
4. **Đánh giá & hiệu chuẩn ngưỡng trên `val`**: Tính Macro PR-AUC trên mẫu đã gán nhãn và chọn ngưỡng tối ưu F-beta từ `precision_recall_curve` của `val`.
5. **Đánh giá cuối trên `test` & đóng gói inference**: Áp dụng ngưỡng đã khóa lên `test` một lần duy nhất; xuất model và suy luận trong `model.eval()` + `torch.inference_mode()` (hoặc ONNX Runtime/`faster-whisper`).

## Guardrails

- **Không dùng API cũ `torch.cuda.amp`**: Dùng `torch.amp.autocast(device_type=...)` và `torch.amp.GradScaler("cuda", ...)`.
- **Không dùng `torch.load(..., weights_only=False)` cho artifact không rõ nguồn gốc**: Tránh rủi ro thực thi mã độc qua `pickle`; ưu tiên `safetensors` hoặc `weights_only=True`.
- **Không biến nhãn `unknown`/`pending` thành `0`**: Luôn truyền `valid_mask` vào loss và metric để không tạo nhãn âm giả.
- **Không quên `model.eval()` và `torch.inference_mode()`**: Thiếu hai bước này làm sai hành vi `Dropout`/`BatchNorm` và tốn VRAM giữ graph.
- **Không tune ngưỡng hoặc chọn checkpoint tốt nhất trực tiếp trên `test`**: Mọi quyết định chọn ngưỡng/hyperparameter chỉ làm trên `val`.
- **Không đảo ngược cực mask hoặc để cả hàng `key_padding_mask=True` khi dùng `MultiheadAttention`**: `nn.MultiheadAttention` quy ước `True = bỏ qua` (ngược với `attention_mask` của HF); phải guard mẫu thiếu toàn bộ modality để tránh `softmax(-inf) -> NaN`.
- **Không đặt `weight_decay` lên `bias`/`LayerNorm` hoặc quên `use_cache=False` khi bật gradient checkpointing**: Tách param groups rõ ràng trong `AdamW` và tắt KV cache trước khi bật checkpointing.

## Bảng tra cứu nhanh

| Tình huống ML | API / Pattern chuẩn |
|---|---|
| Đa nhãn có mẫu `unknown`/`pending` | `F.binary_cross_entropy_with_logits(..., reduction="none")` + `valid_mask` |
| Học giám sát yếu (video-level từ windows) | `mil_topk_pooling` lấy trung bình top-k logits theo chiều thời gian |
| Huấn luyện hỗn hợp FP16 / BF16 | `torch.amp.autocast("cuda", dtype=...)` + `GradScaler` chỉ bật cho `float16` |
| Cắt gradient an toàn khi dùng FP16 | `scaler.unscale_(optimizer)` trước `clip_grad_norm_` |
| Chia cross-validation dữ liệu video/nhóm | `StratifiedGroupKFold` với `groups=video_id` trong `Pipeline` |
| Đánh giá & chọn ngưỡng dữ liệu lệch lớp | Macro PR-AUC + chọn ngưỡng tối ưu F-beta trên `val` |
| Lưu & nạp trọng số mô hình an toàn | `safetensors` hoặc `torch.load(..., map_location=device, weights_only=True)` |
| Cross-modal attention chống `NaN` khi thiếu modality | Đảo cực `~hf_mask.bool()`, guard all-masked row + zero-out trước residual |
| Tối ưu fine-tuning Transformer | `AdamW` `weight_decay=0` cho `ndim<2`/`LayerNorm`/`bias`, `sdpa` + `bfloat16` |

### Mẫu tổng hợp nhanh (PyTorch 2.x Inference & Masked Loss Contract)

```python
import torch
import torch.nn.functional as F


def masked_bce_loss(
    logits: torch.Tensor, targets: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    mask = valid_mask.to(dtype=torch.bool)
    if not mask.any():
        return logits.sum() * 0.0
    safe_targets = torch.where(mask, targets.to(dtype=logits.dtype), 0.0)
    loss = F.binary_cross_entropy_with_logits(logits, safe_targets, reduction="none")
    return (loss * mask.to(dtype=logits.dtype)).sum() / mask.sum().clamp_min(1.0)
```

## Checklist xác minh nhanh

- [ ] Có test nhỏ kiểm tra `masked_bce_with_logits` ra `0.0` không `NaN` khi `valid_mask` toàn `False` hoặc `targets` chứa `NaN` ở vị trí bị mask.
- [ ] Nếu dùng Transformer/Cross-Modal Attention: đã test `key_padding_mask` đúng cực và không sinh `NaN` khi một mẫu bị mask toàn bộ modality.
- [ ] Training step chạy qua 1 batch kiểm tra không lỗi `GradScaler` / `unscale_` / shape mismatch.
- [ ] Không có rò rỉ `test` vào scaler hoặc threshold calibration.
- [ ] Artifact model nạp lại được bằng `weights_only=True` hoặc `safetensors` và chạy inference trong `torch.inference_mode()`.

```bash
uv run ruff check .
uv run mypy src tests
uv run pytest -q
```

## Tài liệu tham chiếu

- [references/pytorch-training-and-losses.md](references/pytorch-training-and-losses.md): Seeding tái lập cho `DataLoader`, modern PyTorch 2.x AMP + `GradScaler` + gradient accumulation, `masked_bce_with_logits`, `mil_topk_pooling`, safe checkpointing và inference.
- [references/sklearn-hf-and-eval.md](references/sklearn-hf-and-eval.md): `Pipeline` + `ColumnTransformer` + `StratifiedGroupKFold`, Macro PR-AUC có mask + calibration ngưỡng F-beta trên `val`, Hugging Face (`revision` + `safetensors`), `faster-whisper` và ONNX Runtime.
- [references/transformer-best-practices.md](references/transformer-best-practices.md): Bẫy phân cực mask & all-masked `NaN` (`SafeCrossModalAttention`), pooling/padding side & VideoMAE/ViT positional constraints, `AdamW` param groups & Pre-LN, `SDPA`/`FlashAttention-2`, `bfloat16`/`finfo.min` và `use_cache=False`.
