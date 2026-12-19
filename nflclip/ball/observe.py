"""Independent, cacheable ball measurements. No event label is used by either detector."""

import hashlib
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field, ValidationError

from ..detect.people import device_name, local_runtime, schedule, usable
from ..frames import ImageArray, Progress, frames, oriented
from ..models import Analysis, Box, Record, Score, Tracking, Transform
from ..settings import BallSettings, Settings
from ..track.camera import Background, estimate
from ..utils import atomic_write, digest


class Hit(Record):
    x: float
    y: float
    diameter: float
    score: Score
    detector: Score | None = None


class View(Record):
    frame: int
    motion: Transform | None
    visual: tuple[Hit, ...]
    network: tuple[Hit, ...] = ()
    changes: dict[str, float] = Field(default_factory=dict)


class Film(Record):
    rows: dict[int, View]


class Predictions(Record):
    rows: dict[int, tuple[Hit, ...]]


def blocked(x: float, y: float, graphics: tuple[Box, ...]) -> bool:
    return any(left <= x <= r and t <= y <= b for left, t, r, b in graphics)


def proposals(
    image: ImageArray, scale: float, graphics: tuple[Box, ...], cfg: BallSettings
) -> tuple[Hit, ...]:
    """Leather-colored objects on turf. Low confidence without further observations."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((0, 41, 30)), np.array((22, 205, 178)))
    mask = cv2.bitwise_or(
        mask, cv2.inRange(hsv, np.array((166, 41, 30)), np.array((180, 205, 178)))
    )
    grass = cv2.inRange(hsv, np.array((30, 28, 25)), np.array((92, 255, 244)))
    height, width = grass.shape
    short = min(height, width)
    hits = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(contour)
        size = np.sqrt(w * h)
        if (
            not max(2.0, short * cfg.min_diameter) < size < short * cfg.max_diameter
            or not 0.38 < w / h < 2.7
        ):
            continue
        fill = cv2.contourArea(contour) / (w * h)
        if fill < 0.25:
            continue
        u, v = (x + w * 0.5) / scale, (y + h * 0.5) / scale
        if blocked(u, v, graphics):
            continue
        margin = max(3, round(size))
        roi = grass[max(0, y - margin) : y + h + margin, max(0, x - margin) : x + w + margin]
        support = float(np.mean(roi > 0))
        if support < 0.57:
            continue
        confidence = min(0.58, 0.38 * support + 0.22 * fill)
        hits.append(
            Hit(
                x=round(u, 2),
                y=round(v, 2),
                diameter=round(size / scale, 2),
                score=round(confidence, 4),
            )
        )
    return tuple(sorted(hits, key=lambda p: -p.score)[:18])


def context(
    path: Path,
    analysis: Analysis,
    tracking: Tracking,
    cfg: Settings,
    cache: Path | None,
    progress: Progress,
) -> tuple[Film, str]:
    token = (
        analysis.model_dump_json()
        + tracking.model_dump_json()
        + cfg.tracking.model_dump_json()
        + str((cfg.ball.motion_size, cfg.ball.min_diameter, cfg.ball.max_diameter))
    )
    key = hashlib.sha256(token.encode()).hexdigest()[:20]
    if cache:
        target = cache / f"ball-camera-v1-{key}.json"
        try:
            saved = Film.model_validate_json(target.read_bytes())
            progress("Cached ball context", 1, 1)
            return saved, key
        except (OSError, ValidationError):
            pass
    m = analysis.media
    scale = min(1.0, cfg.ball.motion_size / max(m.width, m.height))
    boxes: dict[int, dict[str, Box]] = defaultdict(dict)
    for t in tracking.shots:
        for track in t.tracks:
            for p in track.positions:
                boxes[p.frame][track.id] = p.box_px
    rows = {}
    shots = iter(analysis.segments)
    shot = next(shots)
    last = None
    for i, raw in frames(path, m):
        if i == shot.end_frame:
            shot = next(shots)
            last = None
        if usable(shot):
            full = oriented(np.asarray(raw.to_ndarray(format="bgr24"), dtype=np.uint8), m.rotation)
            width, height = (
                max(1, round(full.shape[1] * scale)),
                max(1, round(full.shape[0] * scale)),
            )
            image = np.asarray(
                cv2.resize(full, (width, height), interpolation=cv2.INTER_AREA), dtype=np.uint8
            )
            exclude = [*boxes[i].values(), *shot.graphics_px]
            current = Background.make(image, scale, exclude)
            move = None
            changes: dict[str, float] = {}
            if last is not None and min(width, height) > 24:
                step = estimate(last, current, cfg.tracking)
                if step is not None:
                    move = np.vstack([step, [0.0, 0.0, 1.0]]).tolist()
                    step[:, 2] *= scale
                    before = cv2.warpAffine(last.gray, step, (width, height))
                else:
                    before = last.gray
                difference = cv2.absdiff(before, current.gray)
                for tid, box in boxes[i].items():
                    left, top, r, b = (max(0, round(a * scale)) for a in box)
                    roi = difference[top:b, left:r]
                    if roi.size:
                        changes[tid] = round(float(np.mean(roi > 27)), 4)
            last = current
            rows[i] = View(
                frame=i,
                motion=move,
                visual=proposals(image, scale, shot.graphics_px, cfg.ball),
                changes=changes,
            )
        progress("Ball motion", i + 1, m.frame_count)
    result = Film(rows=rows)
    if cache:
        atomic_write(target, result.model_dump_json())
    return result, key


def infer(
    path: Path,
    analysis: Analysis,
    cfg: BallSettings,
    size: int,
    stride: int,
    cache: Path | None,
    progress: Progress,
) -> tuple[Predictions, str]:
    if cfg.weights.suffix != ".pt" or not cfg.weights.is_file():
        raise FileNotFoundError(f"Missing local checkpoint {cfg.weights}")
    sha = digest(cfg.weights)
    wanted = schedule(analysis, stride)
    token = (
        sha,
        size,
        cfg.candidate_score,
        sorted(wanted),
        analysis.media.rotation,
        cfg.min_diameter,
        cfg.max_diameter,
        [s.graphics_px for s in analysis.segments],
    )
    key = hashlib.sha256(repr(token).encode()).hexdigest()[:20]
    if cache:
        record = cache / f"ball-detector-v1-{key}.json"
        try:
            predictions = Predictions.model_validate_json(record.read_bytes())
            if predictions.rows.keys() == wanted:
                progress("Cached football", 1, 1)
                return predictions, sha
        except (OSError, ValidationError):
            pass
    local_runtime()
    from ultralytics import YOLO

    model = YOLO(str(cfg.weights.resolve()), task="detect")
    labels = [
        i
        for i, c in model.names.items()
        if str(c).strip().lower() in {"football", "ball", "sports ball", "american football"}
    ]
    if not labels:
        raise ValueError("Checkpoint has no football class.")
    device = device_name()
    rows = {}
    m = analysis.media
    short = min(m.width, m.height)
    shots = iter(analysis.segments)
    shot = next(shots)
    for i, raw in frames(path, m):
        if i == shot.end_frame:
            shot = next(shots)
        if i not in wanted:
            continue
        image = oriented(np.asarray(raw.to_ndarray(format="bgr24"), dtype=np.uint8), m.rotation)
        pred = model.predict(
            np.ascontiguousarray(image),
            classes=labels,
            imgsz=size,
            conf=cfg.candidate_score,
            device=device,
            verbose=False,
            save=False,
        )[0]
        hits: list[Hit] = []
        for left, t, r, b, score, _ in pred.boxes.data.cpu().tolist():
            x, y = (left + r) / 2, (t + b) / 2
            if (
                r <= left
                or b <= t
                or not 0.3 < (r - left) / (b - t) < 3.2
                or blocked(x, y, shot.graphics_px)
            ):
                continue
            diam = float(np.sqrt((r - left) * (b - t)))
            if not cfg.min_diameter * short <= diam <= cfg.max_diameter * short:
                continue
            if any(np.hypot(x - a.x, y - a.y) < diam * 0.7 for a in hits):
                continue
            hits.append(
                Hit(
                    x=round(x, 2),
                    y=round(y, 2),
                    diameter=round(diam, 2),
                    score=round(score, 5),
                    detector=round(score, 5),
                )
            )
            if len(hits) == 8:
                break
        rows[i] = tuple(hits)
        progress(f"Football ({device})", len(rows), len(wanted))
    result = Predictions(rows=rows)
    if cache:
        atomic_write(record, result.model_dump_json())
    return result, sha
