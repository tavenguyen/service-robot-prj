# Network SSRF Defense, Cryptography, Hygiene & Supply-Chain

Tài liệu chi tiết về phòng chống SSRF khi tải URL/media ngoài, cryptography/timing attack, che giấu secrets/PII, phòng chống ReDoS, bẫy `assert` và cấu hình SAST/Supply-Chain.

## 1. SSRF Defense & Bounded Outbound HTTP (`httpx`)

Khi ứng dụng tải video/ảnh hoặc gọi webhook từ URL do người dùng cung cấp:
- Chỉ chấp nhận `https`, cấm userinfo (`user:pass@host`) và áp dụng allowlist hostname nếu có thể.
- Giải phân giải DNS trước, chuẩn hóa `ipv4_mapped` (tránh bypass dạng `::ffff:127.0.0.1`), và từ chối mọi IP không phải `is_global` (chặn loopback, private, link-local / cloud metadata `169.254.169.254`, CGNAT, multicast, reserved).
- Đặt `follow_redirects=False` (không tự chạy theo redirect `302` trỏ vào mạng nội bộ), `verify=True`, `timeout=...` và giới hạn `max_bytes` khi stream.

```python
import ipaddress
import socket
from pathlib import Path
from urllib.parse import urlsplit

import httpx


class UnsafeUrlError(ValueError):
    """Raised when an outbound URL fails SSRF validation."""


def _is_forbidden_ip(raw_ip: str) -> bool:
    clean_ip = raw_ip.split("%", 1)[0]
    ip = ipaddress.ip_address(clean_ip)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return (
        not ip.is_global
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_https_url(
    url: str,
    allowed_hosts: frozenset[str] | None = None,
) -> str:
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise UnsafeUrlError("Only valid https:// URLs are allowed")
    if parsed.username or parsed.password:
        raise UnsafeUrlError("URL userinfo is not allowed")
    if parsed.port not in (None, 443):
        raise UnsafeUrlError("Only port 443 is allowed")

    hostname = parsed.hostname.lower()
    if allowed_hosts is not None and hostname not in allowed_hosts:
        raise UnsafeUrlError(f"Host not in allowlist: {hostname!r}")

    try:
        addr_infos = socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM)
    except socket.gaierror as err:
        raise UnsafeUrlError(f"Cannot resolve host: {hostname!r}") from err

    if not addr_infos:
        raise UnsafeUrlError(f"No IP addresses resolved for {hostname!r}")

    for info in addr_infos:
        ip_str = str(info[4][0])
        if _is_forbidden_ip(ip_str):
            raise UnsafeUrlError(f"Resolved IP is not public/global: {ip_str}")

    return url


def download_bounded_media(
    url: str,
    dest_path: Path,
    *,
    allowed_hosts: frozenset[str] | None = None,
    max_bytes: int = 50 * 1024 * 1024,
    timeout_sec: float = 15.0,
) -> int:
    safe_url = validate_public_https_url(url, allowed_hosts=allowed_hosts)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    with httpx.Client(
        follow_redirects=False,
        verify=True,
        timeout=httpx.Timeout(timeout_sec),
    ) as client:
        with client.stream("GET", safe_url) as resp:
            resp.raise_for_status()
            content_len = resp.headers.get("Content-Length")
            if content_len is not None and content_len.isdigit() and int(content_len) > max_bytes:
                raise UnsafeUrlError("Response Content-Length exceeds max_bytes")

            try:
                with dest_path.open("wb") as out:
                    for chunk in resp.iter_bytes(chunk_size=65536):
                        written += len(chunk)
                        if written > max_bytes:
                            raise UnsafeUrlError("Downloaded payload exceeds max_bytes")
                        out.write(chunk)
            except BaseException:
                dest_path.unlink(missing_ok=True)
                raise

    return written
```

**Lưu ý DNS Rebinding (TOCTOU)**: Giữa bước `validate_public_https_url` và bước `httpx` mở kết nối TCP, một DNS server độc hại có thể đổi record sang IP nội bộ (TTL=0). Trong hệ thống production yêu cầu bảo mật cao, cần định tuyến outbound traffic qua egress proxy chuyên biệt (như Smokescreen) hoặc firewall egress chặn dải IP nội bộ ở tầng mạng.

## 2. Cryptography, Tokens, Timing Attack & Password Hashing

- **Token / API Key ngẫu nhiên**: Luôn dùng `secrets.token_urlsafe(32)` hoặc `secrets.token_hex(32)` (CSPRNG); không dùng `random`.
- **So sánh token / HMAC**: Luôn dùng `hmac.compare_digest(expected, provided)` (chạy hằng số thời gian) thay cho `==` để chống timing side-channel.
- **Hash mật khẩu**: Ưu tiên `argon2-cffi` (`argon2.PasswordHasher`) trong production; nếu chỉ dùng stdlib, dùng `hashlib.scrypt` với salt ngẫu nhiên 16 bytes từ `secrets.token_bytes(16)`. Tuyệt đối không dùng MD5, SHA-1 hay SHA-256 thô cho mật khẩu.

```python
import hashlib
import hmac
import secrets


def generate_api_token() -> str:
    return secrets.token_urlsafe(32)


def verify_bearer_token(expected: str, provided: str) -> bool:
    return hmac.compare_digest(expected.encode("utf-8"), provided.encode("utf-8"))


def hash_password_scrypt(password: str) -> tuple[bytes, bytes]:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return salt, digest


def verify_password_scrypt(password: str, salt: bytes, expected_digest: bytes) -> bool:
    actual = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return hmac.compare_digest(expected_digest, actual)
```

## 3. Secrets, Logging Hygiene, `assert` Pitfall & ReDoS

### `pydantic.SecretStr` cho cấu hình nhạy cảm

```python
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class SecuritySettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", extra="ignore")
    api_token: SecretStr


# Khi in log hay repr(), SecretStr tự che thành SecretStr('**********')
# Chỉ mở giá trị thật tại điểm gọi: settings.api_token.get_secret_value()
```

### `logging.Filter` che giấu Bearer Token / API Key

```python
import logging
import re

_SECRET_RE = re.compile(r"(?i)(?:(bearer\s+)[a-z0-9._\-]+|(api[_-]?key\s*[=:]\s*)\S+)")


class SecretRedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        rendered = record.getMessage()
        redacted = _SECRET_RE.sub(lambda m: f"{m.group(1) or m.group(2)}[REDACTED]", rendered)
        if redacted != rendered:
            record.msg = redacted
            record.args = ()
        return True
```

### Bẫy `assert` trong kiểm tra bảo mật

Python cho phép chạy với cờ tối ưu hóa `python -O` (hoặc `PYTHONOPTIMIZE=1`), khi đó toàn bộ câu lệnh `assert` bị bỏ qua ở bytecode. Không bao giờ dùng `assert user.is_admin` hay `assert token_valid`; phải dùng câu lệnh `if ...: raise PermissionError(...)`.

### Phòng chống ReDoS (Catastrophic Backtracking)

Khi lọc từ khóa hoặc khớp pattern trên văn bản dài từ ngoài (transcript ASR, caption):
- Tránh các pattern có quantifier lồng nhau hoặc nhánh chồng lấn như `r"(a+)+$"`, `r"(\w+\s*)+@"`.
- Luôn giới hạn độ dài chuỗi trước khi chạy regex (`if len(text) > max_chars: ...`).
- Với danh sách từ khóa lớn, ưu tiên tìm kiếm bằng `set` / thuật toán Aho-Corasick (`pyahocorasick`) hoặc engine không backtracking như `google-re2`.

## 4. SAST & Supply-Chain Hardening (`pyproject.toml` & CI)

Bật nhóm luật bảo mật `S` (`flake8-bandit`) của Ruff, chỉ miễn trừ `S101` (dùng `assert`) cho thư mục `tests/**`:

```toml
[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B", "SIM", "S"]

[tool.ruff.lint.per-file-ignores]
"tests/**" = ["S101"]
```

Chạy kiểm tra tự động trong local/CI (kèm `uv.lock` để khóa hash dependency và pin `revision` SHA cho Hugging Face model):

```bash
uv run ruff check --select S .
uv run bandit -r src
uv export --frozen --no-emit-project --format requirements-txt -o requirements.lock.txt
uv run pip-audit -r requirements.lock.txt --strict
```
