"""Read field evidence independently of identity, without retaining decoded footage."""

import hashlib
from pathlib import Path

import cv2
import numpy as np
from pydantic import ValidationError

from ..detect.people import usable
from ..frames import ImageArray, Progress, frames, oriented
from ..models import Analysis, Box, Record, Score, Tracking
from ..settings import FieldSettings, Settings
from ..utils import atomic_write
from .anchor import Vote, votes
from .geometry import Matrix, project
from .paint import Paint, masks
from .solve import detect_grid


class EvidenceFrame(Record):
    index: int
    # A forward transform from the previous frame in analysis pixels.
    motion: list[list[float]] | None
    inliers: int
    view: str | None = None
    grid: list[list[float]] | None = None
    marks: int = 0
    stripes: int = 0
    error: float | None = None
    quality: Score = 0
    anchors: tuple[Vote, ...] = ()
    paint_support: Score | None = None


class Evidence(Record):
    width: int
    height: int
    shots: dict[int, tuple[EvidenceFrame, ...]]


def _background(p: Paint, boxes: list[Box], sx: float, sy: float) -> ImageArray:
    mask = cv2.dilate(p.turf, np.ones((11, 11), np.uint8))
    for x, y, r, b in boxes:
        cv2.rectangle(
            mask,
            (round(x * sx) - 3, round(y * sy) - 3),
            (round(r * sx) + 3, round(b * sy) + 3),
            0,
            -1,
        )
    return np.asarray(mask, dtype=np.uint8)


def motion(
    before: ImageArray, after: ImageArray, mask: ImageArray, cfg: FieldSettings
) -> tuple[Matrix | None, int]:
    pts = cv2.goodFeaturesToTrack(before, cfg.flow_features, 0.003, 9, mask=mask)
    if pts is None or len(pts) < cfg.min_flow_points:
        return None, 0
    here, valid, _ = cv2.calcOpticalFlowPyrLK(before, after, pts, np.empty_like(pts))
    if here is None:
        return None, 0
    back, again, _ = cv2.calcOpticalFlowPyrLK(after, before, here, np.empty_like(here))
    if back is None:
        return None, 0
    valid = (
        (valid.ravel() > 0)
        & (again.ravel() > 0)
        & (np.linalg.norm((back - pts)[:, 0], axis=1) < cfg.flow_error)
    )
    if valid.sum() < cfg.min_flow_points:
        return None, 0
    transform, inliers = cv2.estimateAffine2D(
        pts[valid], here[valid], ransacReprojThreshold=cfg.flow_error
    )
    if transform is None or inliers is None:
        return None, 0
    n = int(inliers.sum())
    if n < cfg.min_flow_points or n < 0.5 * valid.sum():
        return None, n
    step = np.asarray(transform, dtype=float)
    if (
        np.linalg.norm(step[:, :2] - np.eye(2)) > cfg.max_flow_change
        or np.linalg.norm(step[:, 2]) > max(before.shape) * 0.25
    ):
        return None, n
    return np.vstack((step, [0.0, 0.0, 1.0])), n


def support(grid: Matrix, white: ImageArray) -> float:
    """Fraction of visible projected stripe samples close to actual white paint."""
    height, width = white.shape
    x, y = np.meshgrid(np.arange(-35, 36, 5), np.arange(0, 53.34, 0.5), indexing="ij")
    uv = project(grid, np.stack((x, y), axis=-1))
    u, v = uv[:, :, 0], uv[:, :, 1]
    valid = (u > 4) & (u < width - 5) & (v > 4) & (v < height - 5)
    if valid.sum() < 35 or np.sum(valid.sum(axis=1) >= 10) < 2:
        return 0.0
    neighborhood = cv2.dilate(white, np.ones((9, 9), np.uint8))
    return float(
        np.mean(neighborhood[v[valid].round().astype(int), u[valid].round().astype(int)] > 0)
    )


def _measure(
    path: Path, analysis: Analysis, tracking: Tracking, cfg: Settings, progress: Progress
) -> Evidence:
    media = analysis.media
    dw, dh = (media.height, media.width) if media.rotation % 180 else (media.width, media.height)
    scale = cfg.field.work_size / max(dw, dh)
    width, height = max(1, round(dw * scale)), max(1, round(dh * scale))
    sx, sy = width / dw, height / dh
    shots = iter(analysis.segments)
    shot = next(shots)
    records: dict[int, list[EvidenceFrame]] = {}
    previous: tuple[ImageArray, ImageArray] | None = None
    prior: Matrix | None = None
    boxes: dict[int, list[Box]] = {}
    for i, frame in frames(path, media):
        if i == shot.end_frame:
            shot = next(shots)
        if i == shot.start_frame:
            previous = prior = None
            boxes = {}
            for track in tracking.shots[shot.index - 1].tracks:
                for p in track.positions:
                    boxes.setdefault(p.frame, []).append(p.box_px)
        if usable(shot) and min(width, height) >= 96:
            frame_pixels = oriented(
                np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8), media.rotation
            )
            img = np.asarray(
                cv2.resize(frame_pixels, (width, height), interpolation=cv2.INTER_AREA),
                dtype=np.uint8,
            )
            for x, y, r, b in shot.graphics_px:
                img[round(y * sy) : round(b * sy), round(x * sx) : round(r * sx)] = 0
            paint = masks(img, cfg.analysis, cfg.field)
            mask = _background(paint, boxes.get(i, []), sx, sy)
            step, n = (
                motion(previous[0], paint.gray, previous[1], cfg.field) if previous else (None, 0)
            )
            previous = (paint.gray, mask)
            fit = None
            if (i - shot.start_frame) % cfg.field.sample_interval == 0 or i == shot.end_frame - 1:
                fit = detect_grid(paint, cfg.field)
            prior = step @ prior if step is not None and prior is not None else None
            if fit:
                prior = fit.matrix
            row = EvidenceFrame(
                index=i,
                motion=step.tolist() if step is not None else None,
                inliers=n,
                view=fit.view if fit else None,
                grid=fit.matrix.tolist() if fit else None,
                marks=fit.marks if fit else 0,
                stripes=fit.stripes if fit else 0,
                error=fit.error if fit else None,
                quality=fit.quality if fit else 0,
                anchors=tuple(votes(paint, fit.matrix)) if fit else (),
                paint_support=round(support(prior, paint.white), 4) if prior is not None else None,
            )
            records.setdefault(shot.index, []).append(row)
        progress("Field landmarks", i + 1, media.frame_count)
    return Evidence(width=width, height=height, shots={s: tuple(t) for s, t in records.items()})


def measure(
    path: Path,
    analysis: Analysis,
    tracking: Tracking,
    cfg: Settings,
    cache: Path | None,
    progress: Progress,
) -> tuple[Evidence, str]:
    token = (
        analysis.model_dump_json()
        + cfg.field.model_dump_json()
        + cfg.analysis.model_dump_json()
        + tracking.model_dump_json()
    )
    key = "landmarks-v1-" + hashlib.sha256(token.encode()).hexdigest()[:20]
    if cache:
        record = cache / (key + ".json")
        try:
            saved = Evidence.model_validate_json(record.read_bytes())
            progress("Cached landmarks", 1, 1)
            return saved, key
        except (OSError, ValidationError):
            pass
    result = _measure(path, analysis, tracking, cfg, progress)
    if cache:
        atomic_write(record, result.model_dump_json())
    return result, key
