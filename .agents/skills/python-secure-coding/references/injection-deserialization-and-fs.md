# Injection, Safe Deserialization & Filesystem Security

Tài liệu chi tiết về phòng chống Command/Argument/SQL/Code Injection, deserialization an toàn (YAML, XML, Pickle, ML Checkpoints) và kiểm soát ranh giới filesystem/archive.

## 1. Command & Argument Injection (`subprocess`)

- Luôn truyền danh sách đối số (`list[str]`) với `shell=False` (mặc định), `check=True` và `timeout=...`.
- **Phòng chống Argument Injection & Protocol Injection**:
  - Với các tiện ích POSIX hỗ trợ `getopt` / end-of-options (`grep`, `git`, `rm`, `cp`), chèn `"--"` trước đối số đường dẫn để tên file bắt đầu bằng `-` không bị hiểu nhầm thành flag.
  - **`ffmpeg` / `ffprobe` không hỗ trợ `"--"`** (truyền `"--"` sẽ báo lỗi `Unrecognized option '-'` / `Option not found`). Thay vào đó, luôn dùng đường dẫn tuyệt đối đã kiểm chứng qua `safe_resolve_under` (luôn bắt đầu bằng `/` hoặc ký tự ổ đĩa, không thể bắt đầu bằng `-`) kết hợp `"-protocol_whitelist", "file"` để chặn protocol injection / SSRF qua các giao thức như `http://`, `concat:`, `subfile:`.

```python
import subprocess
from pathlib import Path


def extract_audio_wav(
    base_dir: Path,
    relative_media: str,
    relative_out_wav: str,
    timeout_sec: float = 30.0,
) -> Path:
    src = safe_resolve_under(base_dir, relative_media)
    dst = safe_resolve_under(base_dir, relative_out_wav)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg",
        "-y",
        "-protocol_whitelist",
        "file",
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        str(dst),
    ]
    subprocess.run(
        cmd,
        shell=False,
        check=True,
        timeout=timeout_sec,
        capture_output=True,
        text=True,
    )
    return dst
```

## 2. SQL Injection & Dynamic Code Execution

### SQL Parameterization (SQLAlchemy 2.0)

Không bao giờ ghép chuỗi hoặc dùng f-string tạo câu SQL; dùng ORM `select(...)` hoặc `text(...).bindparams(...)`:

```python
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession


async def find_video_by_id(session: AsyncSession, external_id: str) -> object | None:
    stmt = text("SELECT id, external_id FROM video_items WHERE external_id = :ext_id").bindparams(
        ext_id=external_id
    )
    result = await session.execute(stmt)
    return result.first()
```

*(Lưu ý: với bảng đã khai báo ORM model, ưu tiên `select(VideoItem).where(VideoItem.external_id == external_id)`.)*

### Thay `eval` / `exec` bằng Parser Dữ liệu

Không bao giờ gọi `eval()` / `exec()` / `compile()` trên chuỗi đầu vào. Dùng `json.loads()` cho dữ liệu có cấu trúc; nếu bắt buộc parse literal Python, giới hạn độ dài chuỗi trước khi gọi `ast.literal_eval()`:

```python
import ast


def parse_safe_literal(raw: str, max_len: int = 4096) -> object:
    if len(raw) > max_len:
        raise ValueError("Input exceeds maximum allowed length")
    return ast.literal_eval(raw)
```

## 3. Safe Deserialization (YAML, XML, Pickle & ML Checkpoints)

| Định dạng | Dạng không an toàn (Cấm) | Dạng an toàn (Bắt buộc) |
|---|---|---|
| JSON | `eval(payload)` | `json.loads(payload)` |
| YAML | `yaml.load(stream, Loader=yaml.Loader)` | `yaml.safe_load(stream)` |
| XML | `xml.etree.ElementTree.fromstring` | `defusedxml.ElementTree.fromstring` |
| Python object | `pickle.loads(data)` / `shelve` / `marshal` | `json` hoặc Pydantic `model_validate_json` |
| ML weights | `torch.load(p, weights_only=False)` từ nguồn ngoài | `safetensors.torch.load_file(p)` hoặc `torch.load(p, map_location=dev, weights_only=True)` |

## 4. Path Traversal, Safe Archive Extraction & Tempfiles

### Kiểm tra ranh giới đường dẫn (`safe_resolve_under`)

Chặn NUL byte, đường dẫn tuyệt đối, ký tự ổ đĩa (`C:...`) và `..` thoát ra ngoài thư mục gốc:

```python
from pathlib import Path


class UnsafePathError(ValueError):
    """Raised when a path escapes its allowed base directory."""


def safe_resolve_under(base_dir: Path, relative_path: str, *, allow_base: bool = False) -> Path:
    if not relative_path or "\x00" in relative_path:
        raise UnsafePathError("Empty or NUL-containing path")

    rel = Path(relative_path)
    if rel.is_absolute() or rel.drive:
        raise UnsafePathError(f"Absolute or drive-qualified path is not allowed: {relative_path!r}")

    base_resolved = base_dir.resolve()
    candidate = (base_resolved / rel).resolve()
    if not candidate.is_relative_to(base_resolved):
        raise UnsafePathError(f"Path escapes base directory: {relative_path!r}")
    if not allow_base and candidate == base_resolved:
        raise UnsafePathError("Target path must refer to a child entry")
    return candidate
```

### Giải nén ZIP an toàn (`safe_extract_zip`)

Header `info.file_size` trong file `.zip` có thể bị giả mạo; phải vừa chặn symlink, kiểm tra `safe_resolve_under`, giới hạn `max_files`, vừa **đếm số byte thực tế đọc theo chunk** để chống zip bomb:

```python
import stat
import zipfile
from pathlib import Path


class ArchiveSecurityError(ValueError):
    """Raised when an archive violates path, symlink or size limits."""


def safe_extract_zip(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_files: int = 500,
    max_total_bytes: int = 100 * 1024 * 1024,
    chunk_size: int = 65536,
) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    total_written = 0

    with zipfile.ZipFile(archive_path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_files:
            raise ArchiveSecurityError(f"Too many entries in zip: {len(infos)} > {max_files}")

        for info in infos:
            unix_mode = info.external_attr >> 16
            if stat.S_ISLNK(unix_mode):
                raise ArchiveSecurityError(f"Symlink entry blocked: {info.filename!r}")

            target = safe_resolve_under(dest_dir, info.filename, allow_base=info.is_dir())
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue

            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    while chunk := src.read(chunk_size):
                        total_written += len(chunk)
                        if total_written > max_total_bytes:
                            raise ArchiveSecurityError("Archive exceeds max_total_bytes limit")
                        dst.write(chunk)
            except BaseException:
                target.unlink(missing_ok=True)
                raise
            extracted.append(target)

    return extracted
```

### Giải nén TAR an toàn (`filter="data"`)

Từ Python 3.12+ (và bản vá 3.11.4+), luôn truyền `filter="data"` cho `tarfile` để tự động chặn path traversal, symlink trỏ ra ngoài và special device files, đồng thời kiểm tra tổng số file và tổng kích thước trước khi giải nén:

```python
import tarfile
from pathlib import Path


def safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    *,
    max_files: int = 500,
    max_total_bytes: int = 100 * 1024 * 1024,
) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as tf:
        members = tf.getmembers()
        if len(members) > max_files:
            raise ArchiveSecurityError(f"Too many entries in tar: {len(members)}")
        declared_total = sum(m.size for m in members if m.isfile())
        if declared_total > max_total_bytes:
            raise ArchiveSecurityError("Tar archive exceeds max_total_bytes")
        tf.extractall(dest_dir, filter="data")
```

*(Lưu ý: nếu xử lý tar không tin cậy ở mức bảo mật cao, nên giải nén vào `tempfile.TemporaryDirectory()` trước, kiểm tra dung lượng thực tế trên đĩa rồi mới chuyển kết quả sang đích.)*

### Temporary Files an toàn (`tempfile`)

Tuyệt đối không dùng `tempfile.mktemp()` (dễ dính race condition `TOCTOU` tạo symlink giả). Luôn dùng `TemporaryDirectory` hoặc `NamedTemporaryFile`:

```python
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory(prefix="media_work_") as tmp_dir:
    work_path = Path(tmp_dir)
    # Xử lý tạm trong work_path; toàn bộ thư mục tự xóa khi thoát khối with
```
