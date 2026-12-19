"""Run the local analyzer on a directory and keep an audit trail for rescoring."""

import json
from pathlib import Path
from typing import Literal

from .cli import ProgressBar
from .export.verify import verify
from .models import ClipError, Record, Report
from .pipeline import analyze
from .utils import atomic_write, digest

Mode = Literal["fast", "quality"]
EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv"}


class Clip(Record):
    name: str
    sha256: str | None = None
    report: str | None = None
    error: str | None = None
    duplicate_of: str | None = None

    def read(self, root: Path, mode: Mode) -> Report:
        if not self.report:
            raise ValueError(f"No report for {self.name}")
        path = (root / self.report).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Report outside run folder")
        report = Report.model_validate_json(path.read_bytes())
        if report.source_sha256 != self.sha256 or report.mode != mode:
            raise ValueError(f"Report mismatch for {self.name}")
        try:
            if verify(report.analysis.media, report.output) != report.verification:
                raise ValueError(f"Verification record mismatch for {self.name}")
        except ClipError as error:
            raise ValueError(f"Invalid verified export for {self.name}: {error}") from error
        return report


class Run(Record):
    mode: Mode
    clips: tuple[Clip, ...]

    @classmethod
    def load(cls, root: Path) -> "Run":
        return cls.model_validate_json((root / "manifest.json").read_bytes())


def run_folder(folder: Path, output: Path, mode: Mode = "fast") -> Run:
    """Use a fresh output directory. Never replace previous reviews or label files."""
    sources = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS and not p.name.startswith(".")
    )
    if not sources:
        raise ValueError("No MP4, MOV, WebM or MKV files found.")
    output.mkdir(parents=True, exist_ok=False)
    clips: list[Clip] = []
    seen: dict[str, str] = {}
    for i, source in enumerate(sources, 1):
        print(f"[{i}/{len(sources)}] {source.name}", flush=True)
        key = None
        try:
            key = digest(source)
            if key in seen:
                clips.append(Clip(name=source.name, sha256=key, duplicate_of=seen[key]))
            else:
                seen[key] = source.name
                video = output / f"{i:03d}" / "review.mp4"
                progress = ProgressBar()
                try:
                    r = analyze(source, video, mode=mode, minimap=True, progress=progress)
                finally:
                    progress.close()
                if r.source_sha256 != key:
                    raise ValueError("File changed during batch.")
                dest = video.with_name(Path(r.output_file).stem + "_report.json")
                clips.append(
                    Clip(name=source.name, sha256=key, report=str(dest.relative_to(output)))
                )
                del r
        except Exception as exc:
            # A bad clip must not discard successful exports. Keep the error visible
            # and return a nonzero exit status after producing the aggregate.
            error = f"{type(exc).__name__}: {exc}"
            print(error, flush=True)
            clips.append(Clip(name=source.name, sha256=key, error=error))
    run = Run(mode=mode, clips=tuple(clips))
    atomic_write(output / "manifest.json", json.dumps(run.model_dump(), indent=2) + "\n")
    return run
