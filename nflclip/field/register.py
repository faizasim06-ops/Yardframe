"""Align changing local yard origins and propagate only well-supported camera fits."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby

import numpy as np

from ..models import FieldFrame, FieldShot, Media, Segment
from ..settings import FieldSettings
from .geometry import MID, Matrix, homography, project, translate
from .observe import EvidenceFrame


@dataclass
class Key:
    row: EvidenceFrame
    offset: int
    aligned: Matrix


def _chains(
    samples: tuple[EvidenceFrame, ...], cfg: FieldSettings
) -> tuple[list[list[Key]], dict[int, Matrix]]:
    """Grid phase is ambiguous by multiples of five. Compare in a common camera frame."""
    chain: list[Key] = []
    chains = []
    camera = {}
    accumulated = np.eye(3)
    basis = np.array([[-4, MID], [0, MID], [4, MID], [0, MID - 3], [0, MID + 3]])
    for row in samples:
        if row.motion is None:
            chain = []
            accumulated = np.eye(3)
        else:
            accumulated = np.asarray(row.motion) @ accumulated
        camera[row.index] = accumulated
        if (
            row.grid is None
            or (row.paint_support or 0) < cfg.min_key_paint
            or row.quality < cfg.min_quality
        ):
            continue
        grid = np.linalg.solve(accumulated, np.asarray(row.grid))
        offset = 0
        if chain:
            last = chain[-1]
            delta = (
                project(np.asarray(np.linalg.solve(last.aligned, grid), dtype=float), basis) - basis
            )
            if last.row.view != row.view or not np.isfinite(delta).all():
                continue
            offset = 5 * round(float(np.median(delta[:, 0])) / 5)
            delta[:, 0] -= offset
            if np.median(np.linalg.norm(delta, axis=1)) > cfg.max_drift_yd:
                # A lone incompatible solve must not break an otherwise coherent run.
                if row.index - last.row.index <= 3 * cfg.sample_interval:
                    continue
                chain = []
                offset = 0
        if not chain:
            chains.append(chain)
        chain.append(Key(row, offset, grid @ translate(-offset)))
    return chains, camera


def _anchor(keys: list[Key], cfg: FieldSettings) -> tuple[int | None, int, float | None, set[str]]:
    by_origin: dict[int, list[tuple[int, int, str, float]]] = defaultdict(list)
    for key in keys:
        for a in key.row.anchors:
            value = a.origin - key.offset
            if 10 <= value <= 110:
                by_origin[value].append((key.row.index, key.offset + a.stripe, a.kind, a.score))
    if not by_origin:
        return None, 0, None, set()
    scores = {x: sum(v[3] for v in votes) for x, votes in by_origin.items()}
    best = max(scores, key=scores.__getitem__)
    chosen = by_origin[best]
    agreement = scores[best] / sum(scores.values())
    sources = {v[2] for v in chosen}
    frames = {v[0] for v in chosen}
    stripes = {v[1] for v in chosen}
    # Repeated reads of one obscured digit alone do not suffice.
    credible = len(stripes) >= 2 or ("goal" in sources and len(frames) >= 3)
    if len(frames) < 2 or agreement < cfg.min_anchor_agreement or not credible:
        return None, len(chosen), round(agreement, 4), set()
    return best, len(chosen), round(agreement, 4), sources


def _blend(
    keys: list[Key], times: Matrix, time: float, nearest: int, cfg: FieldSettings
) -> Matrix | None:
    """Average projected control points, never homography coefficients."""
    anchor = keys[nearest]
    controls = np.array([[-6.0, MID - 6], [-6.0, MID + 6], [6.0, MID - 6], [6.0, MID + 6]])
    controls[:, 0] += anchor.offset
    dt = np.abs(times - time)
    pick = np.where(dt <= min(cfg.max_flow_seconds, dt[nearest] + cfg.blend_window_seconds))[0]
    estimates = []
    weights = []
    for j in pick:
        f = keys[j]
        pts = project(f.aligned, controls)
        if np.isfinite(pts).all():
            estimates.append(pts)
            weights.append(
                (f.row.quality**2)
                * np.exp(-(((dt[j] - dt[nearest]) / cfg.blend_sigma_seconds) ** 2))
            )
    if not estimates:
        return None
    return homography(controls, np.average(estimates, weights=weights, axis=0))


def register(
    shot: Segment,
    samples: tuple[EvidenceFrame, ...],
    media: Media,
    size: tuple[int, int],
    cfg: FieldSettings,
) -> FieldShot:
    blank = tuple(FieldFrame(frame=i) for i in range(shot.start_frame, shot.end_frame))
    chains, camera = _chains(samples, cfg)
    if not chains or max(map(len, chains)) < 2:
        return FieldShot(
            segment=shot.index,
            reference="screen",
            frames=blank,
            reason="Too few consistent yard stripes and hash marks.",
        )
    # Use the best connected solution. An isolated partial reacquisition cannot relocate the play.
    keys = max(chains, key=lambda group: sum(k.row.quality for k in group))
    origin, count, agreement, sources = _anchor(keys, cfg)
    dw, dh = (media.height, media.width) if media.rotation % 180 else (media.width, media.height)
    scale = np.diag([dw / size[0], dh / size[1], 1.0])
    times = np.array([media.seconds_at(k.row.index) for k in keys])
    frames = list(blank)
    start = keys[0].row.index
    stop = keys[-1].row.index
    # Never carry a field across a missing motion link.
    while start > shot.start_frame and samples[start - shot.start_frame].motion is not None:
        start -= 1
    while stop < shot.end_frame - 1 and samples[stop + 1 - shot.start_frame].motion is not None:
        stop += 1
    for i in range(start, stop + 1):
        time = media.seconds_at(i)
        nearest = int(np.argmin(abs(times - time)))
        age = abs(times[nearest] - time)
        source = keys[nearest].row
        row = samples[i - shot.start_frame]
        if age > cfg.max_flow_seconds or (
            row.paint_support is not None and row.paint_support < cfg.min_flow_paint
        ):
            continue
        aligned = _blend(keys, times, time, nearest, cfg)
        if aligned is None:
            continue
        h = scale @ camera[i] @ aligned @ translate(-(origin or 0))
        if abs(h[2, 2]) < 1e-7 or not np.isfinite(h).all():
            continue
        h /= h[2, 2]
        score = source.quality * (1 - cfg.flow_decay * age / cfg.max_flow_seconds)
        if row.paint_support is not None:
            score *= min(1.0, row.paint_support / cfg.full_paint)
        if score < cfg.min_quality:
            continue
        fresh = source.index == i
        frames[i - shot.start_frame] = FieldFrame(
            frame=i,
            source="landmarks" if fresh else "motion",
            yard_to_pixel=h.tolist(),
            confidence=round(score, 4),
            nearest_landmarks=source.index,
            fit_rmse_px=round((source.error or 0) * dw / size[0], 3) if fresh else None,
            hash_count=source.marks if fresh else 0,
            stripe_count=source.stripes if fresh else 0,
            flow_inliers=row.inliers,
            paint_support=row.paint_support,
        )
    # Avoid a distracting flash of coordinates during a momentary reacquisition.
    for valid, run in groupby(frames, key=lambda pose: pose.yard_to_pixel is not None):
        if valid:
            chunk = list(run)
            begin, end = chunk[0].frame, chunk[-1].frame + 1
            if media.seconds_at(end) - media.seconds_at(begin) < cfg.min_run_seconds:
                for j in range(begin - shot.start_frame, end - shot.start_frame):
                    frames[j] = blank[j]
    if not any(f.yard_to_pixel for f in frames):
        return FieldShot(
            segment=shot.index,
            reference="screen",
            frames=blank,
            reason="Paint or motion support was too weak.",
        )
    return FieldShot(
        segment=shot.index,
        reference="absolute" if origin is not None else "relative",
        view=keys[0].row.view,
        anchor_votes=count,
        anchor_agreement=agreement,
        anchor_source="numbers_and_goal"
        if len(sources) == 2
        else "numbers"
        if "number" in sources
        else "goal"
        if sources
        else None,
        frames=tuple(frames),
    )
