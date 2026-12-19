"""Play analysis is local to each eligible, calibrated camera shot."""

from pathlib import Path
from statistics import median

from ..detect.people import usable
from ..frames import Progress
from ..models import Analysis, BallAnalysis, BallShot, FieldAnalysis, Tracking
from ..reads.quarterback import quarterback
from ..settings import Settings
from .events import analyze_play
from .motion import search
from .observe import Predictions, context, infer
from .scene import Scene
from .tackle import primary


def analyze_ball(
    path: Path,
    analysis: Analysis,
    tracking: Tracking,
    field: FieldAnalysis,
    cfg: Settings,
    cache: Path | None,
    progress: Progress,
) -> BallAnalysis:
    data = list(zip(analysis.segments, tracking.shots, field.shots, strict=True))
    film = None
    predictions = Predictions(rows={})
    sha = warning = None
    if any(usable(s) and f.formation and t.tracks for s, t, f in data):
        film, _ = context(path, analysis, tracking, cfg, cache, progress)
        size = cfg.ball.fast_size if tracking.stride > 1 else cfg.ball.quality_size
        try:
            predictions, sha = infer(
                path, analysis, cfg.ball, size, tracking.stride, cache, progress
            )
        except (OSError, ValueError, ImportError, RuntimeError) as error:
            warning = f"Football detector unavailable ({error}). Using motion and formation only."
    jobs: dict[int, tuple[Scene, str]] = {}
    shots: list[BallShot] = []
    for shot, tracks, section in data:
        if not usable(shot):
            result = BallShot(
                segment=shot.index, status="paused", reason="Unsupported view or playback."
            )
        elif not section.formation or not tracks.tracks or film is None:
            result = BallShot(
                segment=shot.index, status="unavailable", reason="No registered formation."
            )
        else:
            scene = Scene(shot, tracks, section, analysis.media, film, predictions, cfg.ball)
            result = analyze_play(scene)
            if (
                len(result.events) == 1
                and result.events[0].kind == "snap"
                and section.view == "sideline"
                and section.formation.direction_x
                and scene.team
            ):
                window = quarterback(tracks, section, result, analysis.media, cfg.reads)
                if window and window.track_id in scene.tracks:
                    qb = scene.tracks[window.track_id]
                    heights = [
                        p.box_px[3] - p.box_px[1]
                        for p in qb.positions
                        if p.frame >= result.events[0].frame
                    ]
                    if (
                        qb.team == scene.team
                        and heights
                        and median(heights)
                        <= scene.short * cfg.ball.wide_flight.max_height_fraction
                    ):
                        jobs[len(shots)] = (scene, qb.id)
        if result.events:
            defender = primary(result, tracks, analysis.media, cfg.ball, cfg.metrics)
            if defender:
                result = result.model_copy(update={"primary_tackler": defender})
        shots.append(result)
    if jobs:
        search(path, analysis.media, jobs, shots, progress)
    return BallAnalysis(
        weights=cfg.ball.weights.name if sha else None,
        weights_sha256=sha,
        warning=warning,
        shots=tuple(shots),
    )
