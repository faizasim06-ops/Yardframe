"""Package the hosted edition, using only the allowlisted source and sanitized checkpoint."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from nflclip.utils import digest

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    "hosted/worker.py",
    "hosted/README.md",
    "hosted/LICENSE",
    "hosted/install.sh",
    "hosted/source.py",
    "hosted/stage.py",
    "scripts/prepare_ball.py",
    "scripts/fetch_models.py",
    "scripts/train_detector.py",
    "scripts/build_web.py",
    "web/index.html",
    "web/design.css",
    "web/mark.svg",
    "web/quality.js",
    "web/review.js",
    "web/tracker.js",
    "web/trim.js",
    "web/api/quality.js",
    "web/vercel.json",
    "web/package.json",
    "pyproject.toml",
]
CHECKPOINT = "ce74ce67b53ec13d83ea23fd47b7c8f30f6297542fd86493a29fb1fef8684239"


def source_archive(target: Path) -> None:
    runtime = ROOT / ".cache/quality/runtime"
    model = runtime / "models/football.pt"
    if digest(model) != CHECKPOINT:
        raise ValueError("Expected the approved sanitized checkpoint.")
    files = [ROOT / name for name in FILES]
    files.extend(sorted((ROOT / "nflclip").rglob("*.py")))
    files.extend(sorted((ROOT / "nflclip/config").glob("*.yaml")))
    files.extend(ROOT / "nflclip/assets/fonts" / name for name in ("Inter.ttf", "OFL.txt"))
    if digest(ROOT / "hosted/worker.py") != digest(runtime / "worker.py"):
        raise ValueError("Worker source and runtime disagree")
    with ZipFile(target, "w", ZIP_DEFLATED) as archive:
        for file in files:
            name = file.relative_to(ROOT).as_posix()
            if file.is_symlink() or file.resolve() != file:
                raise ValueError("No symlinks in source package")
            if name.startswith("nflclip/") and digest(file) != digest(runtime / name):
                raise ValueError("Runtime mismatch")
            data = file.read_bytes()
            if name not in {"hosted/source.py", "hosted/stage.py"} and any(
                p in data.lower()
                for p in (
                    b"/users/",
                    b"@gmail.com",
                    b".codex/",
                    b"vercel_oidc_token",
                    str(Path.home()).lower().encode(),
                )
            ):
                raise ValueError(f"Inspect source file {name}")
            archive.writestr(name, data)
        archive.writestr("models/football.pt", model.read_bytes())
