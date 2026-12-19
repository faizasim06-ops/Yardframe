"""Small, independently scored pose crops with a content-addressed local cache."""

import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from ..detect.people import device_name, local_runtime
from ..frames import Progress, frames, oriented
from ..models import (
    Box,
    FieldShot,
    Media,
    QBWindow,
    Record,
    Score,
    Segment,
    ShotTracks,
    Tracking,
)
from ..settings import ReadSettings
from ..utils import atomic_write, digest

Opening = tuple[Segment, ShotTracks, FieldShot]


class Crop(Record):
    segment: int
    frame: int
    subject: str
    box: Box
    passer: bool


class Pose(Record):
    crop: Crop
    score: Score
    joints: tuple[tuple[float, float, float], ...]


class Observations(Record):
    weights_sha256: str
    poses: tuple[Pose, ...]


def schedule(
    pre: dict[int, Opening],
    media: Media,
    tracking: Tracking,
    windows: dict[int, QBWindow],
    cfg: ReadSettings,
) -> list[Crop]:
    work = []
    for segment, (_s, t, f) in pre.items():
        form = f.formation
        if not form or not form.offense or not form.direction_x:
            continue
        for tr in t.tracks:
            if tr.team != form.offense:
                continue
            next_time = -1.0
            for p in tr.positions:
                xy = p.field_yd or p.local_yd
                if not xy or not p.observed_box_px or media.seconds_at(p.frame) < next_time - 1e-6:
                    continue
                depth = form.direction_x * (form.scrimmage_x_yd - xy[0])
                if not -1 < depth <= cfg.max_depth_yd or abs(xy[1] - 80 / 3) > cfg.line_half_yd + 4:
                    continue
                work.append(
                    Crop(
                        segment=segment,
                        frame=p.frame,
                        box=p.observed_box_px,
                        subject="pre-" + tr.id,
                        passer=False,
                    )
                )
                next_time = media.seconds_at(p.frame) + 1 / cfg.pose_hz
    for t in tracking.shots:
        window = windows.get(t.segment)
        if not window:
            continue
        for tr in t.tracks:
            if tr.id != window.track_id:
                continue
            next_time = -1.0
            for p in tr.positions:
                if (
                    not window.start_s <= media.seconds_at(p.frame) <= window.end_s
                    or media.seconds_at(p.frame) < next_time - 1e-6
                ):
                    continue
                if p.mapping_confidence and p.mapping_confidence > cfg.min_mapping_score:
                    work.append(
                        Crop(
                            segment=t.segment,
                            frame=p.frame,
                            box=p.box_px,
                            subject=tr.id,
                            passer=True,
                        )
                    )
                    next_time = media.seconds_at(p.frame) + 1 / cfg.qb_hz
    return sorted(work, key=lambda c: (c.frame, c.subject))


def iou(a: Box, b: Box) -> float:
    overlap = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0.0, min(a[3], b[3]) - max(a[1], b[1])
    )
    return overlap / max(
        1.0, (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - overlap
    )


def observe(
    path: Path,
    media: Media,
    work: list[Crop],
    cfg: ReadSettings,
    cache: Path | None,
    progress: Progress,
) -> Observations:
    if not cfg.weights.is_file() or cfg.weights.suffix != ".pt":
        raise FileNotFoundError(f"Missing local pose model {cfg.weights}. Run make models.")
    sha = digest(cfg.weights)
    token = (sha, cfg.size, cfg.padding, cfg.min_iou, cfg.min_height, media.rotation, work)
    if cache:
        key = hashlib.sha256(repr(token).encode()).hexdigest()[:20]
        record = cache / f"pose-v1-{key}.json"
        try:
            result = Observations.model_validate_json(record.read_bytes())
            if result.weights_sha256 == sha:
                progress("Cached poses", 1, 1)
                return result
        except (OSError, ValidationError):
            pass
    local_runtime()
    from ultralytics import YOLO

    model = YOLO(str(cfg.weights.resolve()), task="pose")
    device = device_name()
    by_frame: dict[int, list[Crop]] = defaultdict(list)
    for crop in work:
        by_frame[crop.frame].append(crop)
    poses = []
    done = 0
    for i, frame in frames(path, media):
        if i not in by_frame:
            continue
        img = oriented(np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8), media.rotation)
        batch = []
        for c in by_frame[i]:
            x, y, r, b = c.box
            if b - y < cfg.min_height:
                continue
            pad = cfg.padding * max(r - x, b - y)
            left, top = max(0, round(x - pad)), max(0, round(y - pad))
            tile = img[top : round(b + pad), left : round(r + pad)]
            if tile.size:
                batch.append((c, left, top, np.ascontiguousarray(tile)))
        if batch:
            results = model.predict(
                [item[-1] for item in batch],
                imgsz=cfg.size,
                device=device,
                verbose=False,
                save=False,
                conf=0.12,
                rect=False,
            )
            for (c, left, top, _), res in zip(batch, results, strict=True):
                if res.keypoints is None:
                    raise ValueError("The checkpoint must provide 17 human pose keypoints.")
                best = None
                strength = 0.0
                for box, points in zip(
                    res.boxes.data.cpu().tolist(), res.keypoints.data.cpu().tolist(), strict=True
                ):
                    if len(points) != 17 or len(points[0]) != 3:
                        raise ValueError("Unexpected pose format")
                    a, t, u, v, score, _ = box
                    match = iou(c.box, (a + left, t + top, u + left, v + top))
                    if match < cfg.min_iou or match * score <= strength:
                        continue
                    strength = match * score
                    best = Pose(
                        crop=c,
                        score=round(min(match, score), 4),
                        joints=tuple(
                            (round(px + left, 2), round(py + top, 2), round(q, 4))
                            for px, py, q in points
                        ),
                    )
                if best:
                    poses.append(best)
        done += len(by_frame[i])
        progress("Pose crops", done, len(work))
        if done == len(work):
            break
    result = Observations(weights_sha256=sha, poses=tuple(poses))
    if cache:
        atomic_write(record, result.model_dump_json())
    return result
