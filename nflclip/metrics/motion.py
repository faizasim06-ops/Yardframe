"""Differentiate only continuous, calibrated tracks using actual presentation times."""

from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import hypot

import numpy as np

from ..models import Measurement, MotionSample
from ..settings import MetricSettings

MPH = 3600 / 1760


@dataclass(frozen=True)
class Point:
    x: float
    y: float
    q: float

    def distance(self, other: "Point") -> float:
        return hypot(self.x - other.x, self.y - other.y)


Path = dict[int, Point]
Clock = dict[int, float]
Stats = dict[str, Measurement]


def measure(
    value: float | str | bool, q: float, i: int, start: int | None = None, peer: str | None = None
) -> Measurement:
    if isinstance(value, float):
        value = round(value, 4)
    return Measurement(
        value=value, confidence=round(float(q), 4), frame=i, start_frame=start, peer_id=peer
    )


def intervals(
    indices: Iterable[int], clock: Clock, cfg: MetricSettings, path: Path | None = None
) -> Iterator[list[int]]:
    """Split at missing frames, clock jumps or implausible changes of foot location."""
    run: list[int] = []
    for i in sorted(indices):
        if run:
            j = run[-1]
            dt = clock[i] - clock[j]
            if (
                i != j + 1
                or dt > cfg.max_frame_gap_s
                or (
                    path
                    and path[i].distance(path[j]) > dt * cfg.max_speed_yd_s + cfg.max_step_error_yd
                )
            ):
                yield run
                run = []
        run.append(i)
    if run:
        yield run


def motion(path: Path, clock: Clock, cfg: MetricSettings, stats: Stats) -> tuple[MotionSample, ...]:
    """Confidence-weighted local velocity with displacement integrated over measured spans."""
    samples = []
    duration = distance = quality = 0.0
    peaks = []
    for run in intervals(path, clock, cfg, path):
        if clock[run[-1]] - clock[run[0]] < cfg.min_motion_s:
            continue
        t = np.array([clock[i] for i in run])
        xy = np.array([(path[i].x, path[i].y) for i in run])
        q = np.array([path[i].q for i in run])
        speeds: dict[int, tuple[float, float]] = {}
        for k, i in enumerate(run):
            a, b = np.searchsorted(
                t, t[k] + np.array([-1, 1]) * (cfg.velocity_half_window_s + 1e-8)
            )
            # Near an endpoint the nearest sample can fall just outside the half-window.
            # Include it only within this continuous run to retain full timestamp coverage.
            if a == 0 and t[b - 1] - t[a] < cfg.min_fit_span_s and b < len(t):
                b += 1
            if b == len(t) and t[b - 1] - t[a] < cfg.min_fit_span_s and a > 0:
                a -= 1
            if b - a < 3 or t[b - 1] - t[a] < cfg.min_fit_span_s - 1e-8:
                continue
            w = q[a:b] / q[a:b].sum()
            dt = t[a:b] - float(w @ t[a:b])
            centered = xy[a:b] - w @ xy[a:b]
            v = (w * dt) @ centered / float(w @ (dt * dt))
            err = float(np.sqrt(w @ np.sum((centered - dt[:, None] * v) ** 2, axis=1)))
            speed = float(np.linalg.norm(v))
            confidence = min(path[i].q, float(w @ q[a:b])) / (1 + (err / cfg.max_fit_error_yd) ** 2)
            if (
                speed > cfg.max_speed_yd_s
                or err > cfg.max_fit_error_yd
                or confidence < cfg.min_confidence
            ):
                continue
            speeds[i] = (speed, confidence)
        for block in intervals(speeds, clock, cfg):
            if clock[block[-1]] - clock[block[0]] < cfg.peak_support_s:
                continue
            # A peak must persist. A single bad foot placement can mimic a sprint.
            peak_window: deque[tuple[int, float, float]] = deque()
            left = 0
            for k, i in enumerate(block):
                speed, confidence = speeds[i]
                accel = aq = None
                while left < k and clock[i] - clock[block[left + 1]] >= cfg.acceleration_baseline_s:
                    left += 1
                j = block[left]
                if clock[i] - clock[j] >= cfg.acceleration_baseline_s:
                    change = (speed - speeds[j][0]) / (clock[i] - clock[j])
                    if abs(change) <= cfg.max_acceleration_yd_s2:
                        accel = round(change, 4)
                        aq = round(min(confidence, speeds[j][1]), 4)
                samples.append(
                    MotionSample(
                        frame=i,
                        speed_mph=round(speed * MPH, 4),
                        confidence=round(confidence, 4),
                        acceleration_yd_s2=accel,
                        acceleration_confidence=aq,
                    )
                )
                if k:
                    previous = block[k - 1]
                    dt_s = clock[i] - clock[previous]
                    mean_speed = (speed + speeds[previous][0]) / 2
                    if mean_speed >= cfg.stationary_yd_s:
                        distance += mean_speed * dt_s
                    duration += dt_s
                    quality += min(confidence, speeds[previous][1]) * dt_s
                peak_window.append((i, speed, confidence))
                while (
                    len(peak_window) > 1
                    and clock[i] - clock[peak_window[1][0]] >= cfg.peak_support_s
                ):
                    peak_window.popleft()
                if clock[i] - clock[peak_window[0][0]] >= cfg.peak_support_s - 1e-8:
                    # Maximum lower envelope, independent of the number of frames per second.
                    peaks.append(
                        (
                            min(row[1] for row in peak_window),
                            min(row[2] for row in peak_window),
                            i,
                            peak_window[0][0],
                        )
                    )
    if samples and duration >= cfg.min_motion_s - 1e-8:
        if peaks:
            peak, conf, frame, begin = max(peaks)
            stats["max_speed_mph"] = measure(peak * MPH, conf, frame, begin)
        for key, val in (("distance_covered_yd", distance), ("observed_motion_s", duration)):
            stats[key] = measure(val, quality / duration, samples[-1].frame, samples[0].frame)
    return tuple(samples)
