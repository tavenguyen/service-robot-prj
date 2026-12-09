---
name: python-secure-coding
description: >
  Hướng dẫn lập trình Python an toàn theo chuẩn OWASP và CWE: phòng chống
  command/SQL/argument injection, safe deserialization cho YAML/XML/pickle/ML
  artifacts, kiểm soát path traversal và giải nén archive, chống SSRF khi tải
  URL/media, cryptography/secrets/logging hygiene, phòng chống ReDoS và SAST
  (Ruff S rules, Bandit, pip-audit). Dùng khi xử lý input từ ngoài, gọi
  subprocess, nạp model checkpoint, đọc/giải nén file, gọi HTTP outbound hoặc
  review bảo mật code Python.
---

# Python Secure Coding

Skill này cung cấp chuẩn mực lập trình phòng thủ (defensive programming) cho ứng dụng và pipeline ML/media bằng Python nhằm ngăn chặn các lỗ hổng phổ biến theo OWASP và CWE.

## Phạm vi & Khi nào dùng

### Nên dùng khi

- Xử lý input từ người dùng, API payload, URI/URL ngoài hoặc đường dẫn file động.
- Gọi tiến trình ngoài (`ffmpeg`, CLI), truy vấn SQL hoặc parse dữ liệu cấu trúc (YAML, XML, JSON).
- Nạp ML model checkpoint, giải nén archive (`.zip`, `.tar`), xử lý token/mật khẩu/secret hoặc log hệ thống.
- Rà soát bảo mật và chạy SAST trước khi merge code.

### Không dùng hoặc cần phối hợp skill khác

- **Checklist anti-patterns tổng quát (kiến trúc, retry, timeout, hạ tầng)**: phối hợp `python-anti-patterns`.
- **Quy trình review PR, phân loại blocker/major/minor**: phối hợp `code-review-excellence`.
- **Thiết kế schema FastAPI/Pydantic v2, SQLAlchemy 2.0**: phối hợp `python-frameworks`; **nạp model ML**: phối hợp `python-ml-libraries`.

## 6 nguyên tắc cốt lõi Secure Coding in Python

1. **Input Validation & Zero Injection**:
   - Validate chặt dữ liệu ở biên bằng Pydantic v2 (`ConfigDict(extra="forbid")`, regex/enum/giới hạn độ dài).
   - Dùng SQLAlchemy ORM / parameterized `text(...).bindparams(...)`; gọi `subprocess.run([...], shell=False)` (dùng `--` cho POSIX CLI như `grep`/`git`/`cp`, hoặc đường dẫn tuyệt đối + `-protocol_whitelist file` cho `ffmpeg`/`ffprobe`); cấm `eval`/`exec`/`compile`.
2. **Safe Deserialization & ML Artifact Hygiene**:
   - Cấm `pickle`, `shelve`, `marshal`, `yaml.load` (không `SafeLoader`) trên dữ liệu không tin cậy.
   - Ưu tiên `json.loads`, `yaml.safe_load`, `defusedxml`; với trọng số ML, ưu tiên `safetensors` hoặc `torch.load(..., weights_only=True)`.
3. **Filesystem & Archive Boundary Enforcement**:
   - Mọi đường dẫn nhận từ ngoài phải qua `Path.resolve()` + `is_relative_to(base_dir)`.
   - Khi giải nén archive, dùng `tarfile` với `filter="data"`, chặn symlink và đếm tổng file/bytes thực ghi (chống zip-slip và zip bomb); dùng `tempfile.TemporaryDirectory`/`NamedTemporaryFile` thay `mktemp`.
4. **Network & SSRF Defense**:
   - Chỉ cho phép `https` và allowlist host khi tải URL/media từ ngoài; giải phân giải DNS và chặn IP private, loopback, link-local, metadata (`169.254.169.254`).
   - Luôn đặt `timeout`, giới hạn dung lượng stream tải về, giữ `verify=True` và `follow_redirects=False` (tránh redirect sang IP nội bộ).
5. **Cryptography, Secrets & Privacy Hygiene**:
   - Dùng `secrets` cho token ngẫu nhiên, `hmac.compare_digest` chống timing attack, `argon2-cffi` hoặc `hashlib.scrypt` cho mật khẩu (cấm MD5/SHA-1/SHA-256 thô).
   - Lưu secret qua `pydantic.SecretStr`, không hardcode credential và không ghi token/PII vào log.
6. **Shift-Left SAST & Supply-Chain Security**:
   - Bật Ruff `S` rules (`flake8-bandit`), chạy `bandit` và `pip-audit` trong CI; pin dependency bằng `uv.lock` và pin `revision` SHA khi tải model Hugging Face; tuân thủ least privilege.

## Quy trình 5 bước rà soát & gia cố bảo mật

1. **Vẽ lại bề mặt tin cậy (Trust Boundary)**: Xác định mọi đầu vào không tin cậy (HTTP body, query, filename, URL, file upload, checkpoint ngoài).
2. **Siết schema và kiểm tra biên**: Validate kiểu, độ dài, tập giá trị (`Literal`/`StrEnum`) trước khi đưa xuống tầng xử lý.
3. **Thay thế primitive nguy hiểm**: Rà soát mọi điểm gọi `subprocess`, SQL, deserialization, `Path`, `httpx`/`requests`, `random`/`hashlib` theo bảng tra cứu bên dưới.
4. **Giới hạn tài nguyên và xử lý lỗi an toàn**: Áp `timeout`, `max_bytes`, `max_files`, giới hạn độ dài chuỗi trước regex (chống ReDoS), và trả thông báo lỗi tổng quát ra client thay vì traceback.
5. **Chạy SAST và audit dependency**: Chạy `ruff --select S`, `bandit` và `pip-audit` trên toàn bộ mã nguồn và lockfile.

## Bảng tra cứu nhanh lỗ hổng (CWE) -> Giải pháp an toàn

| Lỗ hổng (CWE) | Rủi ro phổ biến | Giải pháp Python chuẩn |
|---|---|---|
| Command / Argument Injection (`CWE-78`, `CWE-88`) | `shell=True`, nối chuỗi lệnh, filename bắt đầu bằng `-` | `subprocess.run([...], shell=False, timeout=...)` + `--` (POSIX CLI) hoặc `Path.resolve()` + `-protocol_whitelist file` (`ffmpeg`) |
| SQL Injection (`CWE-89`) | Nối f-string vào câu lệnh SQL | SQLAlchemy `select(...)` hoặc `text(...).bindparams(...)` |
| Code Injection (`CWE-94`) | `eval()`, `exec()`, `compile()` trên input | `json.loads()` hoặc `ast.literal_eval()` có giới hạn độ dài |
| Unsafe Deserialization (`CWE-502`) | `pickle.loads`, `yaml.load`, `torch.load` mặc định | `json`, `yaml.safe_load`, `safetensors`, `torch.load(..., weights_only=True)` |
| Path Traversal / Zip-Slip (`CWE-22`) | Nối chuỗi đường dẫn hoặc tin `ZipInfo.filename` | `Path.resolve().is_relative_to(base_resolved)`, `tarfile` `filter="data"` |
| SSRF (`CWE-918`) | Tải URL do user cung cấp thẳng qua `httpx`/`requests` | Chỉ `https`, check `ipaddress` là `is_global`, `follow_redirects=False` |
| Weak Crypto / Timing (`CWE-327`, `CWE-208`, `CWE-338`) | `random`, `==` so token, MD5/SHA-256 cho mật khẩu | `secrets`, `hmac.compare_digest`, `argon2-cffi` / `hashlib.scrypt` |
| Log Injection / Secret Exposure (`CWE-532`) | Log nguyên header/token/PII hoặc exception chứa secret | `SecretStr`, `logging.Filter` che token, không lộ traceback ra API |
| ReDoS (`CWE-1333`) | Regex lồng quantifier `(a+)+` trên văn bản dài | Giới hạn độ dài input, dùng `set`/Aho-Corasick hoặc `google-re2` |

## Guardrails

- **Cấm `shell=True`, `verify=False`, `yaml.load`, `pickle.loads`**: Không được xuất hiện trong code production.
- **Cấm dùng `assert` cho kiểm tra bảo mật hoặc phân quyền**: Khi chạy `python -O`, mọi câu lệnh `assert` bị loại bỏ hoàn toàn; luôn dùng `if ...: raise PermissionError(...)` / `ValueError(...)`.
- **Không lộ stack trace hay đường dẫn nội bộ ra HTTP response**: Trả mã lỗi và thông điệp chuẩn hóa cho client, giữ chi tiết ở log server đã lọc secret.
- **Không đặt `S101` ignore toàn cục**: Chỉ miễn trừ `assert` cho `tests/**` trong cấu hình Ruff.

## Rủi ro đặc thù pipeline ML & Media

- **Media tải từ URL ngoài**: Dễ dính SSRF (redirect về `169.254.169.254`), zip/tar bomb khi giải nén frame, hoặc argument/protocol injection (`http://`, `concat:`, `subfile:`) khi gọi `ffmpeg`/`ffprobe`.
- **Trọng số & cấu hình model**: Tránh nạp `.pt`/`.pkl` không kiểm soát (`weights_only=False`); ưu tiên `safetensors` và pin commit SHA `revision` khi kéo từ Hugging Face.
- **Xử lý transcript & metadata dài**: Regex lọc từ khóa nhiều tầng có nguy cơ ReDoS làm treo worker; luôn giới hạn độ dài văn bản đầu vào.

### Mẫu tổng hợp nhanh (Boundary Path Check + Safe Subprocess)

```python
import subprocess
from pathlib import Path


def run_ffprobe_safe(base_dir: Path, relative_media: str) -> str:
    base_resolved = base_dir.resolve()
    target = (base_resolved / relative_media).resolve()
    if not target.is_relative_to(base_resolved) or target == base_resolved:
        raise ValueError("Invalid media path")
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_format", "-i", str(target)],
        shell=False,
        check=True,
        timeout=10.0,
        capture_output=True,
        text=True,
    )
    return proc.stdout
```

## Checklist xác minh nhanh

- [ ] Mọi đường dẫn động, URL ngoài, archive và lệnh `subprocess` đều qua helper kiểm tra biên.
- [ ] Không còn `pickle`/`yaml.load`/`eval`/`shell=True`/`verify=False`/`assert` kiểm tra auth.
- [ ] Chạy qua bộ công cụ SAST và kiểm tra dependency:

```bash
uv run ruff check --select S .
uv run bandit -r src
uv run pip-audit --strict
```

## Tài liệu tham chiếu

- [references/injection-deserialization-and-fs.md](references/injection-deserialization-and-fs.md): Chống command/argument/SQL/code injection, safe deserialization (YAML/XML/ML checkpoints), `safe_resolve_under`, `safe_extract_zip` đếm bytes thực tế, `tarfile` `filter="data"` và `tempfile`.
- [references/network-crypto-and-supply-chain.md](references/network-crypto-and-supply-chain.md): Chống SSRF (`validate_public_https_url`, `httpx` streaming có giới hạn bytes, lưu ý DNS rebinding), `secrets`/`hmac.compare_digest`/`scrypt`, `SecretStr`, `logging.Filter`, bẫy `assert`, phòng chống ReDoS và cấu hình Ruff `"S"` + `bandit` + `pip-audit`.
