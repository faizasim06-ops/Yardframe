"""Link small moving objects in stabilized image coordinates, then test a ballistic fit."""

from dataclasses import dataclass
from itertools import pairwise
from typing import Literal

import numpy as np

from ..field.geometry import Matrix, project
from ..models import BallPosition
from .scene import Sample, Scene


@dataclass
class Arc:
    anchors: list[Sample]
    fit: Matrix
    rmse: float
    confidence: float
    scale: float

    @property
    def start(self) -> int:
        return self.anchors[0].i

    @property
    def end(self) -> int:
        return self.anchors[-1].i

    def pixel(self, scene: Scene, i: int) -> Matrix:
        dt = scene.times[i] - self.anchors[0].time
        return project(scene.camera[i], np.array([1.0, dt, dt**2]) @ self.fit)

    def points(self, scene: Scene, phase: Literal["snap", "flight", "loose"]) -> list[BallPosition]:
        """Only fill bracketed short gaps. Endpoint searches never count as observations."""
        result = []
        actual = {s.i: s for s in self.anchors}
        gaps = {
            i
            for a, b in pairwise(self.anchors)
            if b.time - a.time > scene.cfg.gap_seconds or a.link != b.link
            for i in range(a.i + 1, b.i)
        }
        for i in range(self.start, self.end + 1):
            if i in gaps:
                continue
            sample = actual.get(i)
            if sample:
                result.append(observation(sample, phase, self.confidence))
                continue
            x, y = self.pixel(scene, i)
            err = self.rmse * np.linalg.norm(scene.camera[i][0, :2])
            d = self.scale * np.linalg.norm(scene.camera[i][0, :2])
            result.append(
                BallPosition(
                    frame=i,
                    center_px=(round(x, 2), round(y, 2)),
                    diameter_px=round(d, 2),
                    source="fit",
                    phase=phase,
                    fit_error_px=round(err, 3),
                    confidence=round(self.confidence * 0.66, 3),
                )
            )
        return result


def observation(
    sample: Sample, phase: Literal["snap", "flight", "held", "set", "loose"], confidence: float
) -> BallPosition:
    hit = sample.hit
    return BallPosition(
        frame=sample.i,
        center_px=(hit.x, hit.y),
        diameter_px=hit.diameter,
        source="detector" if hit.detector is not None else "visual",
        phase=phase,
        detector_score=hit.detector,
        confidence=round(min(0.96, confidence * 0.65 + 0.35 * hit.score), 4),
    )


def fit_arc(scene: Scene, points: list[Sample], *, motion_only: bool = False) -> Arc | None:
    """Check duration, travel, velocity, scale and support away from bodies."""
    cfg = scene.cfg
    if len(points) < cfg.min_flight_samples:
        return None
    ts = np.array([p.time - points[0].time for p in points])
    if not cfg.min_flight_seconds <= ts[-1] <= cfg.max_flight_seconds or max(np.diff(ts)) > (
        cfg.wide_flight.max_break_s if motion_only else cfg.gap_seconds
    ):
        return None
    if len({p.link for p in points}) != 1:
        return None
    free = sum(p.open_air for p in points)
    if free < 3 or free < 0.45 * len(points):
        return None
    scale = float(np.median([p.diameter for p in points]))
    net = [p.hit.score for p in points if p.hit.detector]
    pos = np.array([p.xy for p in points])
    chord = np.linalg.norm(pos[-1] - pos[0])
    if chord < cfg.min_travel_diameters * scale or chord / ts[-1] < scale * 11:
        return None
    steps = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    if chord < 0.72 * steps.sum():
        return None
    design = np.stack([np.ones_like(ts), ts, ts * ts], axis=1)
    fit, _, rank, _ = np.linalg.lstsq(design, pos, rcond=None)
    if rank < 3:
        return None
    residual = np.linalg.norm(design @ fit - pos, axis=1)
    rmse = float(np.sqrt(np.mean(residual**2)))
    if rmse > cfg.fit_tolerance * scale or residual.max() > 2 * cfg.fit_tolerance * scale:
        return None
    # A visual-only candidate needs substantially more evidence than a network-supported one.
    if not net and (len(points) < 7 or free < 0.78 * len(points) or chord < scale * 9):
        return None
    if len(net) < 2 and rmse > 0.48 * scale:
        return None
    quality = (
        0.26
        + 0.2 * min(1.0, len(points) / 12)
        + 0.2 * (1.0 - rmse / scale)
        + 0.18 * min(1.0, sum(net) / 2)
        + 0.12 * free / len(points)
    )
    return Arc(points, fit, rmse, round(min(0.94 if net else 0.56, float(quality)), 3), scale)


def flights(scene: Scene, start: int) -> list[Arc]:
    """Bounded multiple hypotheses. Keep alternative histories at velocity discontinuities."""
    cfg = scene.cfg
    paths: list[list[Sample]] = []
    completed: list[list[Sample]] = []
    for i, now in scene.times.items():
        if i < start:
            continue
        paths = [path for path in paths if now - path[-1].time <= cfg.gap_seconds]
        new = []
        for point in scene.hits[i]:
            if point.hit.detector and point.hit.score < 0.095 and not point.open_air:
                continue
            reaches = []
            for path in paths:
                prev = path[-1]
                if point.link != prev.link or now - path[0].time > cfg.max_flight_seconds:
                    continue
                dt = now - prev.time
                if not 0.43 < prev.diameter / point.diameter < 2.35:
                    continue
                delta = point.xy - prev.xy
                speed = float(np.linalg.norm(delta) / dt)
                size = (point.diameter + prev.diameter) / 2
                if not 4 * size < speed < 165 * size:
                    continue
                error = 0.0
                if len(path) > 1:
                    base = path[max(0, len(path) - 4)]
                    drift = (prev.xy - base.xy) * (dt / (prev.time - base.time))
                    error = float(np.linalg.norm(delta - drift) / size)
                    if error > 0.88 + 0.34 * float(np.linalg.norm(drift)) / size:
                        continue
                reaches.append((len(path) + prev.hit.score * 0.3 - error * 0.5, path))
            reaches.sort(key=lambda a: -a[0])
            new.append([point])
            # Preserve a short restart as well as the highest scoring prefix.
            for _, prior in reaches[:2]:
                chain = [*prior, point]
                new.append(chain)
                if len(chain) >= cfg.min_flight_samples:
                    completed.append(chain)
            if reaches and len(reaches[0][1]) > 1:
                new.append([reaches[0][1][-1], point])
        paths.extend(new)
    arcs: list[Arc] = []
    for path in sorted(completed, key=lambda a: -len(a)):
        if any(path[0].i >= a.start - 1 and path[-1].i <= a.end + 1 for a in arcs):
            continue
        fitted = fit_arc(scene, path)
        if fitted and not any(fitted.start <= a.end and fitted.end >= a.start for a in arcs):
            arcs.append(fitted)
    return sorted(arcs, key=lambda a: a.start)
