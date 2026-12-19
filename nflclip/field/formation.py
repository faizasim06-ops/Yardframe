"""Estimate the scrimmage plane from opposing fronts during a stable opening alignment."""

from typing import Literal

import cv2
import numpy as np

from ..frames import ImageArray
from ..models import FieldShot, Formation, Media, Segment, ShotTracks
from ..settings import FieldSettings
from .geometry import MID, WIDTH, Matrix, project


def fronts(a: Matrix, b: Matrix, cfg: FieldSettings) -> tuple[float, float, float] | None:
    """Positive direction score means the offense is on the lower-x side."""
    if min(len(a), len(b)) < cfg.min_team or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    left, right = (a, b) if np.median(a[:, 0]) < np.median(b[:, 0]) else (b, a)

    # The second-most advanced position limits sensitivity to a single bad association.
    def edge(points: Matrix, sign: int) -> float:
        x = points[:, 0]
        second = np.sort(x * sign)[-2] * sign
        close = x[abs(x - second) < cfg.line_tolerance * 0.6]
        return float(np.median(close))

    lo, hi = edge(left, 1), edge(right, -1)
    if not cfg.min_front_separation < hi - lo < cfg.max_line_gap:
        return None
    line = (lo + hi) / 2
    purity = min(float(np.mean(left[:, 0] < line)), float(np.mean(right[:, 0] > line)))
    if purity < cfg.min_purity:
        return None

    def evidence(points: Matrix, sign: int) -> float:
        depth = sign * (line - points[:, 0])
        aligned = (depth >= 0) & (depth <= cfg.line_tolerance + 0.5)
        deep = depth > cfg.max_line_gap * 2.2
        back = (depth > 3.5) & (depth <= 8.5) & (abs(points[:, 1] - MID) < 5)
        # A concentrated front and a central back favor offense. Deep coverage opposes it.
        return float(7 * np.mean(aligned) + 0.85 * int(back.any()) - 0.9 * deep.sum())

    score = evidence(left, 1) - evidence(right, -1)
    return line, purity, score


def estimate(
    shot: Segment, field: FieldShot, tracks: ShotTracks, media: Media, cfg: FieldSettings
) -> Formation | None:
    if not field.frames:
        return None
    observations: dict[int, dict[str, list[tuple[float, float]]]] = {}
    for t in tracks.tracks:
        if t.team is None:
            continue
        for p in t.positions:
            if media.seconds_at(p.frame) - shot.start_seconds > cfg.alignment_seconds:
                break
            if p.confidence > cfg.min_foot_score and p.detector_score is not None:
                observations.setdefault(p.frame, {"A": [], "B": []})[t.team].append(p.foot_px)
    readings = []
    for i, teams in sorted(observations.items()):
        frame = field.frames[i - shot.start_frame]
        if not frame.yard_to_pixel or min(len(pts) for pts in teams.values()) < cfg.min_team:
            continue
        inv = np.asarray(np.linalg.inv(frame.yard_to_pixel), dtype=float)
        a, b = (project(inv, np.asarray(teams[t])) for t in ("A", "B"))
        result = fronts(a, b, cfg)
        if result is None:
            continue
        line, purity, score = result
        readings.append(
            (i, line, purity, score, int(np.median(a[:, 0]) < np.median(b[:, 0])), frame.confidence)
        )
    if len(readings) < cfg.min_alignment_samples:
        return None
    values = np.array(readings)
    line = float(np.median(values[:, 1]))
    if field.reference == "absolute" and not 10 <= line <= 110:
        return None
    stable = values[abs(values[:, 1] - line) < cfg.stable_line_yd]
    if len(stable) < max(cfg.min_alignment_samples, len(readings) * cfg.min_consensus):
        return None
    consistency = min(1.0, len(stable) / len(readings))
    quality = min(
        cfg.max_line_confidence,
        float(np.median(stable[:, 5])),
        float(np.mean(stable[:, 2])) * consistency,
    )
    score = float(np.median(stable[:, 3]))
    confidence = None
    direction: Literal["left", "right", "up", "down"] | None = None
    dx: Literal[1, -1] | None = None
    offense: Literal["A", "B"] | None = None
    if (
        abs(score) >= cfg.min_direction_margin
        and np.mean(score * stable[:, 3] > 0) >= cfg.min_consensus
    ):
        dx = 1 if score > 0 else -1
        if field.view == "end_zone":
            direction = "up" if dx == 1 else "down"
        else:
            direction = "right" if dx == 1 else "left"
        offense = "A" if (dx == 1) == (np.mean(stable[:, 4]) > 0.5) else "B"
        confidence = round(min(quality, 0.42 + 0.12 * abs(score)), 3)
    return Formation(
        scrimmage_x_yd=round(line, 3),
        line_confidence=round(quality, 3),
        direction=direction,
        direction_x=dx,
        direction_confidence=confidence,
        offense=offense,
        sample_frames=tuple(int(x) for x in stable[:, 0]),
    )


def blue_line(img: ImageArray, h: Matrix, estimate_x: float) -> float | None:
    """Use a long TV blue stripe only when it corroborates the player alignment."""
    height, width = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    blue = cv2.inRange(hsv, np.array((79, 72, 30)), np.array((110, 245, 165)))
    axis = np.linspace(estimate_x - 1.0, estimate_x + 1.0, 101)
    x, y = np.meshgrid(axis, np.linspace(0, WIDTH, 160))
    xy = project(h, np.stack((x, y), axis=-1))
    u, v = xy[:, :, 0], xy[:, :, 1]
    valid = (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
    inside = np.zeros_like(valid)
    inside[valid] = blue[v[valid].round().astype(int), u[valid].round().astype(int)] > 0
    strength = inside.sum(axis=0) / np.maximum(1, valid.sum(axis=0))
    k = int(np.argmax(strength))
    if strength[k] < 0.27 or inside[:, k].sum() < 25 or np.ptp(y[inside[:, k], k]) < 13:
        return None
    peak = (strength > 0.7 * strength[k]) & (abs(axis - axis[k]) < 0.16)
    if max(strength[abs(axis - axis[k]) > 0.28], default=0.0) > 0.8 * strength[k]:
        return None
    return float(np.average(axis[peak], weights=strength[peak]))
