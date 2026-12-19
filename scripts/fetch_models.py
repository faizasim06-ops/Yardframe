"""Fetch only the pinned, redistributable-by-license Ultralytics release assets."""

import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

BASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0"
WEIGHTS = {
    "yolo26s-pose.pt": (
        24151790,
        "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    ),
    "yolo26n.pt": (5544453, "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"),
    "yolo26s.pt": (20422725, "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b"),
}


def fetch(folder: Path, name: str, size: int, sha: str) -> None:
    path = folder / name
    if path.exists():
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise SystemExit(f"Unexpected SHA-256 for {path}. Move it aside and retry.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        with urlopen(f"{BASE}/{name}", timeout=60) as response:
            data = response.read(size + 1)
        if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"Download failed verification: {name}")
        with NamedTemporaryFile(dir=folder, delete=False) as staging:
            staging.write(data)
        Path(staging.name).replace(path)
    print(f"Verified {path} ({size:,} bytes)")


if __name__ == "__main__":
    for name, (size, sha) in WEIGHTS.items():
        fetch(Path("models"), name, size, sha)
