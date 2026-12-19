"""Build a clean runtime directory using only the project code and verified checkpoints."""

import hashlib
import pickletools
import shutil
import struct
from pathlib import Path
from zipfile import ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / ".cache/quality/runtime"


def clean_model(path: Path, target: Path) -> None:
    # Convert the training workstation's absolute paths to project-relative ones.
    with ZipFile(path) as original, ZipFile(target, "w") as out:
        for name in original.namelist():
            data = original.read(name)
            if name.endswith("data.pkl"):
                ops = list(pickletools.genops(data))
                for op, s, pos in reversed(ops):
                    if op.name == "BINUNICODE" and s.startswith(str(ROOT)):
                        b = s.replace(str(ROOT), ".", 1).encode()
                        data = (
                            data[: pos + 1]
                            + struct.pack("<I", len(b))
                            + b
                            + data[pos + 5 + len(s.encode()) :]
                        )
            if b"/Users/" in data or b"/private/" in data:
                raise ValueError("Local paths in checkpoint")
            # Freeze artifact timestamps so rebuilding preserves the published checksum.
            entry = ZipInfo(name, date_time=(2026, 12, 15, 23, 43, 28))
            entry.create_system = 3
            out.writestr(entry, data)


def build():
    STAGE.mkdir(parents=True, exist_ok=False)
    for f in sorted((ROOT / "nflclip").rglob("*")):
        if not f.is_file() or f.suffix not in {".py", ".yaml", ".ttf", ".txt"}:
            continue
        dest = STAGE / f.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(f, dest)
    shutil.copyfile(ROOT / "hosted/worker.py", STAGE / "worker.py")
    models = STAGE / "models"
    models.mkdir()
    for name, sha in {
        "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
        "yolo26s-pose.pt": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    }.items():
        src = ROOT / "models" / name
        if hashlib.sha256(src.read_bytes()).hexdigest() != sha:
            raise ValueError("Unexpected model")
        shutil.copyfile(src, models / name)
    clean_model(ROOT / "models/football.pt", models / "football.pt")


if __name__ == "__main__":
    build()
