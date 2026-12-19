"""Densify only short gaps. Retain raw observations alongside smoothed positions."""

from collections.abc import Iterator

import numpy as np
from scipy.signal import savgol_filter

from ..models import Media, Position
from ..settings import TrackingSettings
from .associate import Chain, Hit


def _parts(chain: Chain, cfg: TrackingSettings) -> Iterator[list[Hit]]:
    first = 0
    for j in range(1, len(chain.hits)):
        a, b = chain.hits[j - 1 : j + 1]
        if b.time - a.time > cfg.max_fill_seconds:
            yield chain.hits[first:j]
            first = j
    yield chain.hits[first:]


def positions(chain: Chain, media: Media, cfg: TrackingSettings) -> Iterator[Position]:
    for part in _parts(chain, cfg):
        indices = range(part[0].frame, part[-1].frame + 1)
        t = np.array([media.seconds_at(i) for i in indices])
        times = np.array([h.time for h in part])
        raw = np.array([h.obs.person.box for h in part])
        lookup = {h.frame: h for h in part}
        scores = np.array([h.obs.person.score * (0.5 + 0.5 * h.affinity) for h in part])
        # Resample by presentation time before filtering, including for variable FPS.
        grid = np.linspace(t[0], t[-1], len(t))
        dense = np.stack([np.interp(grid, times, c) for c in raw.T], axis=1)
        if len(grid) > 1:
            window = min(len(grid), round(cfg.smooth_seconds / (grid[1] - grid[0])))
            window -= 1 - window % 2
            if window >= 5:
                dense = savgol_filter(dense, window, 2, axis=0, mode="interp")
        boxes = np.stack([np.interp(t, grid, c) for c in dense.T], axis=1)
        for k, i in enumerate(indices):
            hit = lookup.get(i)
            right = int(np.searchsorted(times, t[k]))
            if hit is None:
                gap = times[right] - times[right - 1]
                support = min(scores[right], scores[right - 1]) * max(
                    0, 1 - gap / cfg.max_fill_seconds
                )
            else:
                support = scores[right]
            x, y, r, b = boxes[k]
            if r <= x or b <= y:
                continue
            yield Position(
                frame=i,
                box_px=(round(x, 2), round(y, 2), round(r, 2), round(b, 2)),
                foot_px=(round((x + r) / 2, 2), round(b, 2)),
                observed_box_px=hit.obs.person.box if hit else None,
                detector_score=hit.obs.person.score if hit else None,
                confidence=round(support, 4),
            )
