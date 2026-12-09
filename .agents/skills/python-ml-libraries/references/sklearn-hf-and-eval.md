# Scikit-learn Pipelines, Imbalanced Evaluation & Inference Runtimes

Tài liệu chi tiết về chống leakage với Scikit-learn, đánh giá và hiệu chuẩn ngưỡng trên dữ liệu mất cân bằng/đa nhãn, cùng pattern an toàn cho Hugging Face, `faster-whisper` và ONNX Runtime.

## 1. Scikit-learn: `Pipeline` + `ColumnTransformer` + `StratifiedGroupKFold`

Luôn đóng gói toàn bộ bước biến đổi vào `Pipeline` và chia fold theo `groups=video_id` để đảm bảo các clip/frame cùng một video không bao giờ xuất hiện ở cả tập train và val.

```python
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_tabular_pipeline(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> Pipeline:
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def cross_validate_grouped(
    X: pd.DataFrame,
    y: npt.NDArray[np.int64],
    groups: npt.NDArray[np.str_],
    numeric_cols: list[str],
    categorical_cols: list[str],
    n_splits: int = 5,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]]:
    splitter = StratifiedGroupKFold(n_splits=n_splits)
    oof_predictions: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]] = []
    for train_idx, val_idx in splitter.split(X, y, groups=groups):
        pipe = build_tabular_pipeline(numeric_cols, categorical_cols)
        pipe.fit(X.iloc[train_idx], y[train_idx])
        probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
        oof_predictions.append((val_idx, probs))
    return oof_predictions
```

## 2. Imbalanced Evaluation (Macro PR-AUC) & Threshold Calibration (F-beta)

Trên bài toán phân loại nội dung nhạy cảm mất cân bằng, Accuracy dễ gây ảo giác cao và ROC-AUC có thể quá lạc quan khi lớp âm áp đảo. Ưu tiên **PR-AUC (`average_precision_score`)** và hiệu chuẩn ngưỡng tối ưu **F-beta** (`beta=2.0` ưu tiên Recall) trên tập `val`.

```python
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, precision_recall_curve


@dataclass(frozen=True, slots=True)
class MultiLabelPrAucReport:
    per_label: dict[str, float | None]
    macro_pr_auc: float | None


def compute_masked_macro_pr_auc(
    y_true: npt.NDArray[np.float64],
    y_prob: npt.NDArray[np.float64],
    valid_mask: npt.NDArray[np.bool_],
    label_names: list[str],
) -> MultiLabelPrAucReport:
    if y_true.shape != y_prob.shape or y_true.shape != valid_mask.shape:
        raise ValueError("y_true, y_prob and valid_mask must have identical shapes")
    if y_true.shape[1] != len(label_names):
        raise ValueError("label_names length must match number of columns")

    per_label: dict[str, float | None] = {}
    scores: list[float] = []
    for idx, name in enumerate(label_names):
        mask = valid_mask[:, idx]
        yt = y_true[mask, idx]
        yp = y_prob[mask, idx]
        if yt.size == 0 or np.unique(yt).size < 2:
            per_label[name] = None
            continue
        ap = float(average_precision_score(yt, yp))
        per_label[name] = ap
        scores.append(ap)

    macro = float(np.mean(scores)) if scores else None
    return MultiLabelPrAucReport(per_label=per_label, macro_pr_auc=macro)


def calibrate_fbeta_threshold(
    y_true_val: npt.NDArray[np.int64],
    y_prob_val: npt.NDArray[np.float64],
    beta: float = 2.0,
) -> tuple[float, float]:
    """Tìm ngưỡng tối ưu F-beta trên tập val; trả về (best_threshold, best_fbeta)."""
    if beta <= 0.0:
        raise ValueError("beta must be > 0")
    if np.unique(y_true_val).size < 2:
        raise ValueError("Validation labels must contain both positive and negative classes")

    precision, recall, thresholds = precision_recall_curve(y_true_val, y_prob_val)
    # precision[-1] và recall[-1] không gắn với threshold tương ứng
    p = precision[:-1]
    r = recall[:-1]
    beta_sq = beta**2
    denom = beta_sq * p + r
    f_scores = np.divide(
        (1.0 + beta_sq) * p * r,
        denom,
        out=np.zeros_like(p, dtype=np.float64),
        where=denom > 0.0,
    )
    best_idx = int(np.argmax(f_scores))
    return float(thresholds[best_idx]), float(f_scores[best_idx])
```

Quy trình chuẩn: chạy `calibrate_fbeta_threshold` trên `val` để chốt `best_threshold`, lưu ngưỡng vào artifact cấu hình và chỉ đánh giá trên `test` đúng một lần sau khi khóa toàn bộ thiết kế.

## 3. Hugging Face, `faster-whisper` & ONNX Runtime

### Hugging Face (`transformers` + `safetensors`)

- Luôn pin `revision` (commit SHA hoặc tag cụ thể) khi gọi `from_pretrained` để tránh model bị thay đổi ngầm theo thời gian.
- Ưu tiên `use_safetensors=True` (tránh `pickle`), luôn bật `truncation=True` và `max_length` rõ ràng ở tokenizer, và suy luận trong `torch.inference_mode()`.

```python
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "xlm-roberta-base"
REVISION = "<pinned-commit-sha>"  # Pin commit SHA hoặc tag phát hành cố định thay vì "main"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    revision=REVISION,
    use_safetensors=True,
).eval()


@torch.inference_mode()
def score_texts(texts: list[str], max_length: int = 256) -> torch.Tensor:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    encoded = {k: v.to(model.device) for k, v in encoded.items()}
    outputs = model(**encoded)
    return torch.softmax(outputs.logits, dim=-1).cpu()
```

### `faster-whisper` (CTranslate2 ASR)

- `transcribe()` trả về `segments` là một **generator** lười biếng; phải duyệt hết `segments` trước khi đóng tài nguyên hoặc trả kết quả ra khỏi service.
- Bật `vad_filter=True` để bỏ khoảng lặng dài, giảm hallucination và tăng tốc đáng kể.

```python
from pathlib import Path
from faster_whisper import WhisperModel

whisper = WhisperModel("small", device="cuda", compute_type="float16")


def transcribe_audio(audio_path: Path, language: str | None = None) -> list[dict[str, object]]:
    segments, _info = whisper.transcribe(
        str(audio_path),
        language=language,
        vad_filter=True,
        word_timestamps=True,
    )
    return [
        {"start": seg.start, "end": seg.end, "text": seg.text.strip()}
        for seg in segments
        if seg.text.strip()
    ]
```

### ONNX Runtime

Khởi tạo `InferenceSession` một lần khi startup (ví dụ trong `lifespan` của FastAPI) và tái sử dụng cho mọi batch:

```python
from pathlib import Path
import numpy as np
import numpy.typing as npt
import onnxruntime as ort


class OnnxClassifier:
    def __init__(self, model_path: Path) -> None:
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

    def predict_logits(self, batch: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        outputs = self._session.run(None, {self._input_name: batch})
        return np.asarray(outputs[0], dtype=np.float32)
```
