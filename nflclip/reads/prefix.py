"""Build a separate tracking and registration history ending strictly before each snap."""

from bisect import bisect_left
from pathlib import Path

from ..detect.people import Detections, detect, usable
from ..field.run import locate, map_field
from ..frames import Progress
from ..models import Analysis, BallAnalysis, FieldShot, Segment, ShotTracks
from ..settings import Detector, Settings
from ..track.run import track


def split(
    analysis: Analysis, plays: BallAnalysis, cfg: Settings
) -> tuple[Analysis, dict[int, int]]:
    media = analysis.media
    times = [media.seconds_at(i) for i in range(media.frame_count)]
    spans: list[Segment] = []
    source = {}

    def append(shot: Segment, start: int, end: int, live: bool) -> None:
        if start >= end:
            return
        if live:
            source[len(spans)] = shot.index
        spans.append(
            shot.model_copy(
                update=dict(
                    index=len(spans) + 1,
                    start_frame=start,
                    end_frame=end,
                    start_seconds=media.seconds_at(start),
                    end_seconds=media.seconds_at(end),
                    graphics_px=(),
                    view="wide_game" if live else "unknown",
                )
            )
        )

    for shot, b in zip(analysis.segments, plays.shots, strict=True):
        snap = next((e.frame for e in b.events if e.kind == "snap"), None)
        first = shot.start_frame
        if snap is not None and usable(shot):
            start = max(first, bisect_left(times, times[snap] - cfg.reads.pre_seconds))
            stop = min(
                snap,
                bisect_left(
                    times,
                    max(
                        times[start] + cfg.reads.min_window, times[snap] - cfg.reads.freeze_seconds
                    ),
                ),
            )
            if stop < snap and stop - start >= cfg.field.min_alignment_samples:
                append(shot, first, start, False)
                append(shot, start, stop, True)
                first = stop
        append(shot, first, shot.end_frame, False)
    return Analysis(media=media, segments=tuple(spans)), source


def isolate(
    path: Path,
    analysis: Analysis,
    plays: BallAnalysis,
    model: Detector,
    cfg: Settings,
    cache: Path | None,
    progress: Progress,
    detections: Detections | None = None,
) -> dict[int, tuple[Segment, ShotTracks, FieldShot]]:
    pre, source = split(analysis, plays, cfg)
    if not source:
        return {}
    # Reuse only raw per-frame boxes. Refit uniforms, identities, camera and fronts
    # independently. Whole-shot smoothing, formation and team votes would leak later frames.
    if detections is None:
        detections, _ = detect(path, analysis, model, cfg.detection.low_score, cache, progress)
    samples = {
        i: detections.samples[i]
        for k in source
        for i in range(pre.segments[k].start_frame, pre.segments[k].end_frame)
        if i in detections.samples
    }
    raw = Detections(
        samples=samples, device=detections.device, weights_sha256=detections.weights_sha256
    )
    cfg = cfg.model_copy(
        update={
            "field": cfg.field.model_copy(
                update={
                    "sample_interval": cfg.reads.grid_interval,
                    "min_run_seconds": cfg.reads.min_window * 0.85,
                }
            )
        }
    )
    tracks = track(path, pre, model, cfg, cache, progress, raw=raw)
    field = map_field(path, pre, tracks, cfg, cache, progress)
    tracked = locate(pre, tracks, field)
    return {n: (pre.segments[k], tracked.shots[k], field.shots[k]) for k, n in source.items()}
