# Transformer Best Practices (PyTorch 2.x & Hugging Face)

Tài liệu kỹ thuật về các bẫy phổ biến khi huấn luyện và suy luận Transformer (encoder văn bản, decoder và Multimodal/Cross-Modal Transformer như VideoMAE/MulT).

## 1. Bẫy phân cực Mask & All-Masked `NaN`

### Đối chiếu phân cực 3 API hay nhầm nhất

| API | Giá trị **giữ lại (attend)** | Giá trị **che đi (bỏ qua)** | Cách chuyển từ HF `attention_mask` |
|---|---|---|---|
| Hugging Face `attention_mask` | `1` / `True` | `0` / `False` | Chuẩn đầu vào từ tokenizer |
| `nn.MultiheadAttention(..., key_padding_mask=...)` (bool) | `False` | `True` | `key_padding_mask = ~hf_attention_mask.bool()` |
| `F.scaled_dot_product_attention(..., attn_mask=...)` (bool) | `True` | `False` | `attn_mask = hf_attention_mask.bool()[:, None, None, :]` |

### All-Masked `NaN` Trap trong Cross-Modal Attention

Khi toàn bộ một hàng của `key_padding_mask` là `True` (ví dụ video mất hoàn toàn kênh âm thanh hoặc bị Modality Dropout), mọi điểm chú ý đều mang `-inf` khiến `softmax` sinh `NaN` và phá hỏng gradient của cả batch.

```python
import torch
import torch.nn as nn


class SafeCrossModalAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(
        self,
        query: torch.Tensor,
        kv: torch.Tensor,
        kv_padding_mask: torch.Tensor | None = None,
        query_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """query: (B, L_q, E), kv: (B, L_kv, E), padding_mask: True = pad."""
        if query.ndim != 3 or kv.ndim != 3:
            raise ValueError(f"Expected 3D tensors, got query={query.shape}, kv={kv.shape}")
        if query.shape[0] != kv.shape[0] or query.shape[2] != kv.shape[2]:
            raise ValueError(f"Batch/embed mismatch: query={query.shape}, kv={kv.shape}")
        if kv.shape[1] == 0:
            return torch.zeros_like(query)

        batch_size, l_q, _ = query.shape
        l_kv = kv.shape[1]
        has_valid_kv: torch.Tensor | None = None
        safe_kv_mask: torch.Tensor | None = None

        if kv_padding_mask is not None:
            if kv_padding_mask.shape != (batch_size, l_kv):
                raise ValueError(
                    f"Expected kv_padding_mask {(batch_size, l_kv)}, got {kv_padding_mask.shape}"
                )
            kv_pad = kv_padding_mask.to(dtype=torch.bool)
            has_valid_kv = (~kv_pad).any(dim=1)
            safe_kv_mask = kv_pad.clone()
            if (~has_valid_kv).any():
                # Mở tạm 1 vị trí giả để softmax không chia 0/0 -> NaN, sau đó zero-out kết quả
                safe_kv_mask[~has_valid_kv, 0] = False

        attn_out, _ = self.attn(
            query,
            kv,
            kv,
            key_padding_mask=safe_kv_mask,
            need_weights=False,
        )
        if has_valid_kv is not None:
            attn_out = attn_out * has_valid_kv[:, None, None].to(dtype=attn_out.dtype)

        if query_padding_mask is not None:
            if query_padding_mask.shape != (batch_size, l_q):
                raise ValueError(
                    f"Expected query_padding_mask {(batch_size, l_q)}, got {query_padding_mask.shape}"
                )
            q_valid = (~query_padding_mask.to(dtype=torch.bool))[:, :, None].to(dtype=attn_out.dtype)
            attn_out = attn_out * q_valid

        return attn_out
```

## 2. Pooling, Padding Side & Positional Constraints

- **Encoder-only (BERT, RoBERTa, XLM-R, ViSoBERT)**: dùng right-padding mặc định; khi gộp biểu diễn câu, nhân `attention_mask` trước khi chia trung bình để không tính cả padding token.
- **Decoder-only (LLM)**: khi batch inference hoặc generation, đặt `tokenizer.padding_side = "left"` (đảm bảo đã gán `pad_token`) và trích xuất **last non-padding token** thay vì lấy index `0` hay mean pooling.
- **Ràng buộc vị trí & độ dài**:
  - Luôn truyền `truncation=True` và `max_length`; với transcript dài hơn `max_length`, dùng sliding window (`return_overflowing_tokens=True, stride=...`) hoặc chia cửa sổ có overlap thay vì cắt bỏ phần sau.
  - Với **VideoMAE / ViT**, positional embedding 3D/2D phụ thuộc trực tiếp vào `num_frames` và `image_size` lúc pretrain; khi đổi độ phân giải hoặc số frame phải giữ đúng cấu hình pretrain hoặc nội suy `pos_embed` tường minh.

```python
import torch


def masked_mean_pooling(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """hidden_states: (B, L, D), attention_mask: (B, L) với 1 = token thật."""
    mask = attention_mask.to(dtype=hidden_states.dtype).unsqueeze(-1)
    summed = (hidden_states * mask).sum(dim=1)
    # Dùng clamp_min(1.0) thay vì 1e-9 vì 1e-9 underflow về 0.0 trên FP16
    counts = mask.sum(dim=1).clamp_min(1.0)
    return summed / counts


def extract_last_nonpad_token(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Lấy hidden state của token thật cuối cùng (hỗ trợ cả left-padding và right-padding)."""
    seq_len = hidden_states.shape[1]
    positions = torch.arange(seq_len, device=hidden_states.device)
    last_idx = (attention_mask.bool() * (positions + 1)).argmax(dim=1)
    batch_idx = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    return hidden_states[batch_idx, last_idx]
```

## 3. Fine-tuning Discipline (`AdamW`, Differential LR, Warmup & Pre-LN)

- Miễn `weight_decay = 0.0` cho mọi tham số có `ndim < 2` (tự động bao phủ `bias`, `LayerNorm.weight`, `RMSNorm.weight`) hoặc tên chứa `bias`, `layernorm`, `layer_norm`, `rmsnorm`, `rms_norm`, `pos_embed`, `cls_token`.
- Tách learning rate: nhỏ cho pretrained backbone (`1e-5`–`5e-5`), lớn hơn cho classification/fusion head mới (`1e-4`–`1e-3`).
- Dùng linear warmup 5–10% tổng số step đầu kết hợp cosine/linear decay; khi tự dựng `nn.TransformerEncoderLayer`, đặt `norm_first=True` (**Pre-LN**) và `batch_first=True` để ổn định gradient.

```python
from typing import Any

import torch
import torch.nn as nn


def build_transformer_param_groups(
    model: nn.Module,
    backbone_lr: float = 2e-5,
    head_lr: float = 1e-4,
    weight_decay: float = 0.01,
    head_prefixes: tuple[str, ...] = ("head", "classifier", "fusion"),
) -> list[dict[str, Any]]:
    no_decay_tokens = (
        "bias",
        "layernorm",
        "layer_norm",
        "rmsnorm",
        "rms_norm",
        "pos_embed",
        "cls_token",
    )
    buckets: dict[tuple[bool, bool], list[torch.nn.Parameter]] = {
        (False, True): [],
        (False, False): [],
        (True, True): [],
        (True, False): [],
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_head = name.startswith(head_prefixes) or any(f".{p}." in name for p in head_prefixes)
        no_decay = param.ndim < 2 or any(tok in name.lower() for tok in no_decay_tokens)
        buckets[(is_head, not no_decay)].append(param)

    groups: list[dict[str, Any]] = []
    for (is_head, use_decay), params in buckets.items():
        if params:
            groups.append(
                {
                    "params": params,
                    "lr": head_lr if is_head else backbone_lr,
                    "weight_decay": weight_decay if use_decay else 0.0,
                }
            )
    return groups
```

## 4. Attention Backends (`SDPA` / `FlashAttention-2`), Precision & VRAM $O(L^2)$

- **Attention Backend**: Dùng `attn_implementation="sdpa"` làm mặc định an toàn trên PyTorch 2.x; `flash_attention_2` yêu cầu `torch.float16` hoặc `torch.bfloat16` (không chạy fast kernel với `float32`). Không tự tạo 4D float mask đè lên causal mask mặc định của Hugging Face khi dùng SDPA/FlashAttention.
- **Độ chính xác số học**: Ưu tiên `torch.bfloat16` trên GPU Ampere+; nếu dùng `torch.float16`, che attention logit bằng `torch.finfo(scores.dtype).min` thay vì `-1e9` (vì `-1e9` vượt giới hạn `-65504` của FP16).
- **Quản lý VRAM $O(L^2)$**: Khi bật `model.gradient_checkpointing_enable()`, **bắt buộc** đặt `model.config.use_cache = False` (nếu mô hình có KV cache). Với video hoặc văn bản dài, cắt cửa sổ trượt cố định thay vì đẩy chuỗi quá dài gây tràn bộ nhớ $O(L^2)$.

```python
import torch
from transformers import AutoModel, PreTrainedModel


def load_transformer_for_training(model_id: str, revision: str) -> PreTrainedModel:
    model = AutoModel.from_pretrained(
        model_id,
        revision=revision,
        use_safetensors=True,
        attn_implementation="sdpa",
        torch_dtype=torch.bfloat16,
    )
    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    model.gradient_checkpointing_enable()
    return model


def mask_attention_scores(scores: torch.Tensor, keep_mask: torch.Tensor) -> torch.Tensor:
    """Che logit an toàn với cả FP16/BF16 bằng torch.finfo(scores.dtype).min."""
    neg_inf = torch.finfo(scores.dtype).min
    return scores.masked_fill(~keep_mask.bool(), neg_inf)
```

## 5. Checklist rà soát nhanh trước khi train/deploy Transformer

- [ ] Đã đối chiếu đúng cực mask (`attention_mask` `1=attend` vs `key_padding_mask` `True=pad`).
- [ ] Cross-modal attention xử lý được mẫu thiếu toàn bộ modality (`all-masked`) mà không sinh `NaN`.
- [ ] Mask giá trị âm trong FP16 dùng `torch.finfo(dtype).min`, không hardcode `-1e9`.
- [ ] Pooling và `padding_side` khớp kiến trúc (mean pooling right-pad cho encoder; last non-pad token left-pad cho decoder).
- [ ] `AdamW` param groups đã miễn `weight_decay` cho `ndim < 2`, `bias`, `LayerNorm`/`RMSNorm`, `pos_embed`.
- [ ] Tự dựng Transformer block dùng `norm_first=True` (Pre-LN); bật `gradient_checkpointing_enable()` đi kèm `use_cache=False`.
- [ ] Đã kiểm tra giới hạn `max_length` / `num_frames` / `image_size` khớp với checkpoint pretrain.
