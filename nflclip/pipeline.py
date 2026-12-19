"""One local analysis run. Only publish after re-probing the muxed candidate."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import ValidationError

from .ball.run import analyze_ball
from .detect.people import Detections
from .export.verify import verify
from .export.video import encode, remux
from .field.run import locate, map_field
from .frames import Progress
from .grading.run import analyze_grades
from .ingest.probe import probe
from .ingest.scene import segment
from .metrics.run import analyze_metrics
from .models import Analysis, ClipError, Media, Report, Verification
from .reads.quarterback import pose_views
from .reads.run import analyze_reads
from .render.summary import save_summary
from .settings import Settings
from .track.run import track
from .utils import atomic_write, digest

INGEST_VERSION = "5"


def _quiet(stage: str, completed: int, total: int) -> None:
    pass


def _ingest(source: Path, config: Settings, cache: Path | None, progress: Progress) -> Analysis:
    if cache is not None:
        key = hashlib.sha256(config.analysis.model_dump_json().encode()).hexdigest()
        record = cache / f"ingest-v{INGEST_VERSION}-{key[:16]}.json"
        if record.is_file():
            try:
                cached = Analysis.model_validate_json(record.read_bytes())
            except (OSError, ValidationError):
                pass
            else:
                progress("Cached ingest", 1, 1)
                return cached
    progress("Probe", 0, 1)
    media = probe(source)
    progress("Probe", 1, 1)
    analysis = Analysis(media=media, segments=segment(source, media, config.analysis, progress))
    if cache is not None:
        atomic_write(record, analysis.model_dump_json())
    return analysis


def _checked_mux(
    source: Path, encoded: Path, candidate: Path, media: Media
) -> tuple[Media, Verification]:
    remux(source, encoded, candidate, media)
    actual = probe(candidate)
    return actual, verify(media, actual)


def _fallback(source: Path, output: Path) -> Path | None:
    """Avoid overwriting an unrelated file when a different container is necessary."""
    suffix = {".webm": ".mkv", ".mkv": ".mkv", ".mov": ".mov"}.get(source.suffix.lower())
    if output.suffix.lower() != ".mp4" or suffix is None:
        return None
    for index in range(1, 1000):
        name = f"{output.stem}_preserved" + (f"_{index}" if index > 1 else "")
        video = output.with_name(name + suffix)
        report = video.with_name(name + "_report.json")
        png = video.with_name(name + "_summary.png")
        if not any(p.exists() or p.is_symlink() for p in (video, report, png)):
            return video
    return None


def analyze(
    source: Path,
    output: Path,
    *,
    mode: Literal["fast", "quality"] = "fast",
    settings: Settings | None = None,
    debug: bool | None = None,
    tracking: bool = True,
    weights: Path | None = None,
    player_markers: bool | None = None,
    referees: bool | None = None,
    track_ids: bool | None = None,
    field: bool = True,
    yard_lines: bool | None = None,
    scrimmage: bool | None = None,
    direction: bool | None = None,
    minimap: bool | None = None,
    primary_tackler: bool | None = None,
    roster: dict[str, str] | None = None,
    yards_to_go: dict[int, float] | None = None,
    metrics: bool = True,
    reads: bool = True,
    grades: bool = True,
    summary: bool = True,
    end_card: bool | None = None,
    pose_weights: Path | None = None,
    pre_snap: bool | None = None,
    vision_cone: bool | None = None,
    read_counter: bool | None = None,
    read_target: bool | None = None,
    ball: bool = True,
    ball_weights: Path | None = None,
    ball_marker: bool | None = None,
    ball_trail: bool | None = None,
    possession: bool | None = None,
    timeline: bool | None = None,
    cache_dir: Path | None = Path(".cache"),
    progress: Progress = _quiet,
) -> Report:
    """Render a verified clip and a sibling JSON report. Input and output must differ."""
    source = source.resolve()
    output = output.absolute()
    report_path = output.with_name(f"{output.stem}_report.json")
    if not source.is_file():
        raise ClipError(f"Input file does not exist: {source}")
    if output.suffix.lower() not in (".mp4", ".mkv", ".mov"):
        raise ClipError("Select an .mp4, .mov or .mkv destination.")
    destinations = [output, report_path]
    if summary:
        destinations.append(output.with_name(output.stem + "_summary.png"))
    for destination in destinations:
        if destination.exists() and (not destination.is_file() or destination.samefile(source)):
            raise ClipError(f"Cannot use {destination} as a destination. Keep the original intact.")
    output.parent.mkdir(parents=True, exist_ok=True)
    cfg = settings or Settings.load()
    theme = cfg.debug if debug is None else cfg.debug.model_copy(update={"enabled": debug})
    encoding = cfg.encode.quality if mode == "quality" else cfg.encode.fast
    key = digest(source)
    cache = None if cache_dir is None else cache_dir / key
    analysis = _ingest(source, cfg, cache, progress)
    detector = cfg.detection.fast if mode == "fast" else cfg.detection.quality
    if weights is not None:
        detector = detector.model_copy(update={"weights": weights})
    samples: list[Detections] = []
    # Speed uncertainty does not prevent measuring a helmet's direction.
    # Events, timing, grading and export retain the original playback flags.
    geometry = pose_views(analysis) if reads and field and ball else analysis
    tracks = (
        track(source, geometry, detector, cfg, cache, progress, capture=samples if reads else None)
        if tracking
        else None
    )
    options = {"players": player_markers, "referees": referees, "track_ids": track_ids}
    markers = cfg.markers.model_copy(update={k: v for k, v in options.items() if v is not None})
    registration = None
    if field and tracks and not tracks.warning:
        registration = map_field(source, geometry, tracks, cfg, cache, progress)
        tracks = locate(analysis, tracks, registration)
    switches = dict(
        yard_lines=yard_lines,
        scrimmage=scrimmage,
        direction=direction,
        minimap=minimap,
        primary_tackler=primary_tackler,
    )
    style = cfg.field_overlay.model_copy(
        update={k: v for k, v in switches.items() if v is not None}
    )
    plays = None
    if ball and registration and tracks:
        if ball_weights:
            cfg = cfg.model_copy(
                update={"ball": cfg.ball.model_copy(update={"weights": ball_weights})}
            )
        plays = analyze_ball(source, analysis, tracks, registration, cfg, cache, progress)
    study = None
    if reads and plays and registration and tracks:
        if pose_weights:
            cfg = cfg.model_copy(
                update={"reads": cfg.reads.model_copy(update={"weights": pose_weights})}
            )
        study = analyze_reads(
            source,
            analysis,
            tracks,
            registration,
            plays,
            detector,
            cfg,
            cache,
            progress,
            samples[0] if samples else None,
        )
    samples.clear()
    toggles = dict(
        pre_snap=pre_snap,
        vision_cone=vision_cone,
        read_counter=read_counter,
        read_target=read_target,
    )
    read_style = cfg.read_overlay.model_copy(
        update={k: v for k, v in toggles.items() if v is not None}
    )
    measurements = None
    if metrics and registration and tracks:
        progress("Metrics", 0, 1)
        measurements = analyze_metrics(analysis, tracks, registration, plays, cfg.metrics)
        progress("Metrics", 1, 1)
    scores = None
    if grades and measurements and plays:
        progress("Grades", 0, 1)
        scores = analyze_grades(measurements, plays, cfg.grading)
        progress("Grades", 1, 1)
    card_theme = (
        cfg.cards if end_card is None else cfg.cards.model_copy(update={"end_card": end_card})
    )
    flags = dict(
        ball_marker=ball_marker, ball_trail=ball_trail, possession=possession, timeline=timeline
    )
    play_style = cfg.play_overlay.model_copy(
        update={k: v for k, v in flags.items() if v is not None}
    )
    with TemporaryDirectory(dir=output.parent, prefix=".nflclip-") as temp:
        encoded = Path(temp) / "silent.mp4"
        candidate = Path(temp) / ("candidate" + output.suffix)
        encode(
            source,
            encoded,
            analysis,
            encoding,
            theme,
            progress,
            tracks,
            markers,
            registration,
            style,
            plays,
            play_style,
            study,
            cfg.reads,
            read_style,
            scores,
            card_theme,
            measurements,
            roster,
            yards_to_go,
        )
        progress("Verify", 0, 1)
        warning = None
        try:
            actual, checks = _checked_mux(source, encoded, candidate, analysis.media)
        except ClipError as error:
            fallback = _fallback(source, output)
            if fallback is None:
                raise ClipError(f"{error} Export withheld.") from error
            # Only the container changes. Preserve the already-rendered frames and all audio.
            output = fallback
            candidate = candidate.with_suffix(output.suffix)
            report_path = output.with_name(f"{output.stem}_report.json")
            try:
                actual, checks = _checked_mux(source, encoded, candidate, analysis.media)
            except ClipError as retry:
                raise ClipError(
                    f"MP4 failed: {error} Fallback failed: {retry} Export withheld."
                ) from retry
            warning = f"MP4 withheld. {error} Verified fallback saved as {output.name}."
        if digest(source) != key:
            raise ClipError("Source changed while processing. Export withheld.")
        index = scores.summary_segment if scores else None
        if index is None and plays:
            index = next(
                (b.segment for b in plays.shots if any(e.kind == "snap" for e in b.events)), None
            )
        png = output.with_name(output.stem + "_summary.png")
        report = Report(
            roster=roster or {},
            yards_to_go=yards_to_go or {},
            grades=scores,
            summary_segment=index if summary else None,
            summary_file=png.name if summary else None,
            source_sha256=key,
            tracking=tracks,
            field=registration,
            ball=plays,
            metrics=measurements,
            reads=study,
            output_file=output.name,
            warning=warning,
            mode=mode,
            debug_overlay=theme.enabled,
            analysis=analysis,
            output=actual,
            verification=checks,
        )
        staged_png = Path(temp) / "summary.png"
        if summary:
            save_summary(report, cfg, staged_png)
        staged_report = Path(temp) / "report.json"
        staged_report.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf8")
        candidate.replace(output)
        staged_report.replace(report_path)
        if summary:
            staged_png.replace(png)
        progress("Verify", 1, 1)
        return report
