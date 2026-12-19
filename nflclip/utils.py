"""Common subprocess and stage-cache utilities."""

import hashlib
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

from .models import ClipError


def run(*args: str) -> str:
    try:
        result = subprocess.run(args, capture_output=True, text=True, check=True)
    except FileNotFoundError as error:
        raise ClipError(f"Missing {args[0]}. Install FFmpeg with ffprobe on PATH.") from error
    except subprocess.CalledProcessError as error:
        raise ClipError(f"{args[0]} failed: {error.stderr.strip()[-1200:]}") from error
    return result.stdout


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def atomic_write(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
