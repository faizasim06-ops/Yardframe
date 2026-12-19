"""Decode visual evidence once per sampled frame and isolate camera state per shot."""

import hashlib
from collections.abc import Iterator
from pathlib import Path
from pickle import UnpicklingError

import cv2
import numpy as np
from pydantic import ValidationError

from ..detect.appearance import Vector
from ..detect.field import Observation, observe
from ..detect.people import Detections, detect, usable
from ..frames import Progress, frames, oriented
from ..models import Analysis, Segment, ShotTracks, Tracking
from ..settings import Detector, Settings
from ..teams.colors import Uniforms, fit
from ..utils import atomic_write
from .associate import Chain, Tracker
from .camera import Background, estimate

Samples = list[tuple[int, float, list[Observation], Vector | None]]


def _match(samples: Samples, cfg: Settings) -> tuple[list[Chain], Uniforms | None]:
    uniforms = fit([o for _, _, obs, _ in samples for o in obs], cfg.tracking)
    tracker = Tracker(cfg.tracking, uniforms)
    for i, time, obs, motion in samples:
        tracker.step(i, time, obs, motion)
    return tracker.confirmed(), uniforms


def associate(
    path: Path, analysis: Analysis, detections: Detections, cfg: Settings, progress: Progress
) -> Iterator[tuple[Segment, list[Chain], int, int, Uniforms | None]]:
    shots = iter(analysis.segments)
    shot = next(shots)
    tc = cfg.tracking
    samples: Samples = []
    last: Background | None = None
    estimates = count = 0
    media = analysis.media
    factor = min(1.0, tc.work_size / max(media.width, media.height))
    for i, frame in frames(path, media):
        if i == shot.end_frame:
            chains, uniforms = _match(samples, cfg)
            yield shot, chains, estimates, count, uniforms
            shot = next(shots)
            samples = []
            last = None
            estimates = count = 0
        if i in detections.samples:
            candidates = detections.samples[i]
            original = oriented(
                np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8), media.rotation
            )
            small = np.asarray(
                cv2.resize(
                    original,
                    (
                        max(1, round(original.shape[1] * factor)),
                        max(1, round(original.shape[0] * factor)),
                    ),
                    interpolation=cv2.INTER_AREA,
                ),
                dtype=np.uint8,
            )
            obs = observe(original, small, candidates, shot.graphics_px, cfg)
            background = Background.make(
                small, factor, [p.box for p in candidates] + list(shot.graphics_px)
            )
            motion = estimate(last, background, tc) if last else None
            estimates += int(motion is not None)
            count += 1
            samples.append((i, media.seconds_at(i), obs, motion))
            last = background
        progress("Track", i + 1, media.frame_count)
    chains, uniforms = _match(samples, cfg)
    yield shot, chains, estimates, count, uniforms


def track(
    path: Path,
    analysis: Analysis,
    model: Detector,
    cfg: Settings,
    cache: Path | None,
    progress: Progress,
    *,
    raw: Detections | None = None,
    capture: list[Detections] | None = None,
) -> Tracking:
    """Fall back to a verified, full-length export if the optional model fails."""
    from ..teams.assign import identify, separate_kits

    def empty(reason: str | None) -> Tracking:
        return Tracking(
            weights=model.weights.name,
            weights_sha256=None,
            device=None,
            stride=model.stride,
            input_size=model.size,
            warning=reason,
            shots=tuple(
                ShotTracks(segment=s.index, status="unavailable" if usable(s) else "paused")
                for s in analysis.segments
            ),
        )

    if not any(usable(s) for s in analysis.segments):
        return empty(None)
    try:
        if raw is None:
            detections, upstream = detect(
                path, analysis, model, cfg.detection.low_score, cache, progress
            )
        else:
            detections = raw
            upstream = hashlib.sha256(raw.model_dump_json().encode()).hexdigest()
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        KeyError,
        AttributeError,
        EOFError,
        UnpicklingError,
        cv2.error,
    ) as error:
        return empty(f"Tracking unavailable. {error}")
    if capture is not None:
        capture.append(detections)
    token = (
        upstream,
        analysis.model_dump_json(),
        cfg.analysis.model_dump_json(),
        cfg.tracking.model_dump_json(),
        model.model_dump_json(),
    )
    key = hashlib.sha256(repr(token).encode()).hexdigest()[:20]
    if cache:
        record = cache / f"tracks-v2-{key}.json"
        try:
            saved = Tracking.model_validate_json(record.read_bytes())
            if saved.weights_sha256 == detections.weights_sha256:
                progress("Cached tracks", 1, 1)
                return saved
        except (OSError, ValidationError):
            pass
    results = []
    for shot, chains, estimates, count, uniforms in associate(
        path, analysis, detections, cfg, progress
    ):
        original_count = len(chains)
        chains = separate_kits(chains, uniforms, cfg.tracking)
        tracks = tuple(
            identify(t, uniforms, shot.index, n, analysis.media, cfg.tracking)
            for n, t in enumerate(chains, 1)
        )
        results.append(
            ShotTracks(
                segment=shot.index,
                status="tracked" if tracks else "no_tracks" if count else "paused",
                detector_frames=count,
                motion_estimates=estimates,
                identity_breaks=len(chains) - original_count,
                palette=uniforms.palette() if uniforms else {},
                tracks=tracks,
            )
        )
    result = Tracking(
        weights=model.weights.name,
        weights_sha256=detections.weights_sha256,
        device=detections.device,
        stride=model.stride,
        input_size=model.size,
        shots=tuple(results),
    )
    if cache:
        atomic_write(record, result.model_dump_json())
    return result
