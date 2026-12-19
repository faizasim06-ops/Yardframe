"""Register each shot and add valid yard observations to the tracked positions."""

from pathlib import Path

import cv2
import numpy as np
from pydantic import ValidationError

from ..detect.people import usable
from ..frames import Progress, frames, oriented
from ..models import Analysis, FieldAnalysis, FieldShot, Media, Position, Tracking
from ..settings import FieldSettings, Settings
from ..utils import atomic_write
from .formation import blue_line, estimate
from .geometry import LENGTH, WIDTH, Matrix, project
from .observe import measure
from .register import register


def _confirm(
    path: Path, media: Media, sections: list[FieldShot], analysis: Analysis, cfg: FieldSettings
) -> None:
    """Look for a TV stripe only in a narrow band about an independent formation estimate."""
    wanted = {}
    for k, section in enumerate(sections):
        if not section.formation or section.view != "sideline":
            continue
        indices = section.formation.sample_frames
        for ix in np.linspace(0, len(indices) - 1, cfg.paint_confirm_frames).round().astype(int):
            wanted[indices[ix]] = k
    if not wanted:
        return
    readings: dict[int, list[float]] = {}
    last = max(wanted)
    for i, frame in frames(path, media):
        if i in wanted:
            k = wanted[i]
            section = sections[k]
            formation = section.formation
            if not formation:
                continue
            pose = section.frames[i - analysis.segments[k].start_frame]
            image = oriented(
                np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8), media.rotation
            )
            line = blue_line(image, np.array(pose.yard_to_pixel), formation.scrimmage_x_yd)
            if line is not None:
                readings.setdefault(k, []).append(line)
        if i >= last:
            break
    for k, values in readings.items():
        est = sections[k].formation
        if est and len(values) >= 3 and np.ptp(values) < cfg.paint_confirm_spread_yd:
            more = est.model_copy(
                update={
                    "scrimmage_x_yd": round(float(np.median(values)), 3),
                    "source": "formation_and_paint",
                }
            )
            sections[k] = sections[k].model_copy(update={"formation": more})


def _position(
    p: Position, inverse: Matrix, section: FieldShot, confidence: float, dh: int
) -> Position:
    if p.box_px[3] >= dh - 1 or p.foot_px[1] < 0:
        return p
    xy = project(inverse, np.asarray(p.foot_px))
    if not np.isfinite(xy).all():
        return p
    x, y = map(float, xy)
    key = "field_yd" if section.reference == "absolute" else "local_yd"
    if not 0 <= y <= WIDTH or (key == "field_yd" and not 0 <= x <= LENGTH):
        return p
    if key == "field_yd" and section.anchor_agreement is not None:
        confidence = min(confidence, section.anchor_agreement)
    return p.model_copy(
        update={
            key: (round(x, 3), round(y, 3)),
            "mapping_confidence": round(min(confidence, p.confidence), 4),
        }
    )


def locate(analysis: Analysis, tracking: Tracking, field: FieldAnalysis) -> Tracking:
    dh = analysis.media.width if analysis.media.rotation % 180 else analysis.media.height
    sections = []
    for shot, section in zip(tracking.shots, field.shots, strict=True):
        inverse = {
            f.frame: (np.asarray(np.linalg.inv(f.yard_to_pixel), dtype=float), f.confidence)
            for f in section.frames
            if f.yard_to_pixel is not None
        }
        tags = []
        for track in shot.tracks:
            positions = tuple(
                _position(p, inverse[p.frame][0], section, inverse[p.frame][1], dh)
                if p.frame in inverse
                else p
                for p in track.positions
            )
            tags.append(track.model_copy(update={"positions": positions}))
        sections.append(shot.model_copy(update={"tracks": tuple(tags)}))
    return tracking.model_copy(update={"shots": tuple(sections)})


def map_field(
    path: Path,
    analysis: Analysis,
    tracking: Tracking,
    cfg: Settings,
    cache: Path | None,
    progress: Progress,
) -> FieldAnalysis:
    def fallback(message: str) -> FieldAnalysis:
        return FieldAnalysis(
            length_yd=LENGTH,
            width_yd=WIDTH,
            shots=tuple(
                FieldShot(
                    segment=s.index, reference="screen" if usable(s) else "paused", reason=message
                )
                for s in analysis.segments
            ),
        )

    if not any(usable(shot) for shot in analysis.segments):
        return fallback("No eligible live game view.")
    try:
        ev, upstream = measure(path, analysis, tracking, cfg, cache, progress)
        if cache:
            record = cache / f"field-v1-{upstream}.json"
            try:
                result = FieldAnalysis.model_validate_json(record.read_bytes())
                if len(result.shots) == len(analysis.segments):
                    progress("Cached field", 1, 1)
                    return result
            except (OSError, ValidationError):
                pass
        sections = []
        for shot, tracks in zip(analysis.segments, tracking.shots, strict=True):
            if not usable(shot):
                sections.append(
                    FieldShot(
                        segment=shot.index,
                        reference="paused",
                        reason="View or playback unsuitable.",
                    )
                )
                continue
            field = register(
                shot, ev.shots.get(shot.index, ()), analysis.media, (ev.width, ev.height), cfg.field
            )
            formation = estimate(shot, field, tracks, analysis.media, cfg.field)
            sections.append(field.model_copy(update={"formation": formation}))
        _confirm(path, analysis.media, sections, analysis, cfg.field)
        result = FieldAnalysis(length_yd=LENGTH, width_yd=WIDTH, shots=tuple(sections))
    except (np.linalg.LinAlgError, cv2.error, FloatingPointError, OverflowError) as exc:
        return fallback(f"Field geometry unavailable. {type(exc).__name__}")
    if cache:
        atomic_write(record, result.model_dump_json())
    progress("Register field", 1, 1)
    return result
