"""Presentation-only smoothing in yards. Raw field observations stay in the report."""

from dataclasses import dataclass

import numpy as np

from ..models import Media, ShotTracks
from ..settings import FieldTheme, MarkerTheme


@dataclass(frozen=True)
class Dot:
    track: str
    color: str
    x: float
    y: float
    confidence: float


def map_tracks(
    tracks: ShotTracks, media: Media, style: FieldTheme, markers: MarkerTheme, absolute: bool
) -> dict[int, list[Dot]]:
    """Fit local lines over actual timestamps, suppressing large foot jumps and duplicate IDs."""
    result: dict[int, list[Dot]] = {}
    for track in tracks.tracks:
        if track.kind != "player" or not track.team:
            continue
        rows = []
        for p in track.positions:
            point = p.field_yd if absolute else p.local_yd
            if point and p.mapping_confidence:
                rows.append((p.frame, media.seconds_at(p.frame), *point, p.mapping_confidence))
        if not rows:
            continue
        data = np.asarray(rows)
        breaks = np.flatnonzero(np.diff(data[:, 0]) != 1) + 1
        for section in np.split(data, breaks):
            t, xy, q = section[:, 1], section[:, 2:4], section[:, 4]
            for k, (frame, now, _, _, score) in enumerate(section):
                dt = t - now
                near = abs(dt) <= style.map_smooth_seconds
                delta = dt[near]
                pos = xy[near]
                weights = q[near] * np.exp(-2 * (delta / style.map_smooth_seconds) ** 2)
                if score < markers.show_threshold:
                    # A single low score can be shown only when bracketed within this ID.
                    strong = q[near] >= markers.show_threshold
                    if not ((strong & (delta < 0)).any() and (strong & (delta > 0)).any()):
                        continue
                point = xy[k]
                if len(pos) >= 3:
                    # Two robust reweighting steps limit the influence of a bad foot box.
                    for _ in range(3):
                        mean = np.average(pos, axis=0, weights=weights)
                        center = float(np.average(delta, weights=weights))
                        slope = (
                            ((delta - center) * weights)
                            @ pos
                            / max(1e-9, float(weights @ (delta - center) ** 2))
                        )
                        point = mean - center * slope
                        residual = np.linalg.norm(pos - (point + delta[:, None] * slope), axis=1)
                        weights = (
                            weights
                            * np.minimum(1.0, style.map_outlier_yd / np.maximum(residual, 1e-5))
                            ** 2
                        )
                    if np.linalg.norm(xy[k] - point) > 2 * style.map_outlier_yd:
                        continue
                result.setdefault(int(frame), []).append(
                    Dot(
                        track.id,
                        tracks.palette[track.team],
                        float(point[0]),
                        float(point[1]),
                        float(score),
                    )
                )
    for i, dots in result.items():
        unique: list[Dot] = []
        for dot in sorted(dots, key=lambda d: -d.confidence):
            if not any(
                a.color == dot.color
                and (a.x - dot.x) ** 2 + (a.y - dot.y) ** 2 < style.map_duplicate_yd**2
                for a in unique
            ):
                unique.append(dot)
        result[i] = unique
    return result
