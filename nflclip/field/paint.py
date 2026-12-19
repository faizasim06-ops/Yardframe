"""Turf-supported paint, major stripes and rows of short one-yard hash marks."""

from dataclasses import dataclass

import cv2
import numpy as np

from ..frames import ImageArray
from ..settings import FieldSettings, SceneSettings
from .geometry import Matrix


@dataclass
class Paint:
    white: ImageArray
    turf: ImageArray
    gray: ImageArray


def masks(img: ImageArray, scene: SceneSettings, cfg: FieldSettings) -> Paint:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = np.asarray(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
    turf = np.asarray(
        cv2.inRange(hsv, np.array(scene.turf_min_hsv), np.array(scene.turf_max_hsv)), dtype=np.uint8
    )
    # Use a histogram median to avoid sorting every pixel.
    hist = cv2.calcHist([gray], [0], turf, [256], [0, 256]).ravel()
    bg = np.searchsorted(np.cumsum(hist), hist.sum() * 0.5)
    level = max(cfg.paint_min, min(204, int(bg) + cfg.paint_contrast))
    paint = cv2.inRange(
        hsv, np.array((0, 0, level)), np.array((180, cfg.paint_max_saturation, 255))
    )
    return Paint(np.asarray(paint, dtype=np.uint8), turf, gray)


def stripes(white: ImageArray, turf: ImageArray, cfg: FieldSettings) -> Matrix:
    """Find lines x = m*y + c. Refit centers using the support along each stripe."""
    h, w = white.shape
    lines = cv2.HoughLinesP(
        white,
        1,
        np.pi / 720,
        threshold=cfg.hough_votes,
        minLineLength=cfg.min_stripe,
        maxLineGap=cfg.max_stripe_gap,
    )
    if lines is None:
        return np.empty((0, 2))
    out: list[tuple[float, float]] = []
    scan = np.arange(0, h, 2)
    offsets = np.arange(-6, 7)
    lengths = np.abs(lines[:, 0, 3] - lines[:, 0, 1])
    for x, y, a, b in lines[np.argsort(-lengths)[:140], 0, :]:
        if abs(b - y) < cfg.min_stripe * 0.68 or abs(x - a) > abs(b - y) * cfg.max_slope:
            continue
        m = (a - x) / (b - y)
        c = x - y * m
        if any(abs((m - u) * h / 2 + c - v) < 12 and abs(m - u) < 0.06 for u, v in out):
            continue
        xs = (m * scan + c).round().astype(int)
        inside = (xs > 8) & (xs < w - 9)
        xx, yy = xs[inside], scan[inside]
        if len(yy) < cfg.min_stripe / 3:
            continue
        nearby = (turf[yy, xx - 8] > 0) | (turf[yy, xx + 8] > 0)
        values = white[yy[:, None], xx[:, None] + offsets[None, :]] > 0
        count = values.sum(axis=1)
        good = (count > 0) & (count < 12) & nearby
        if good.sum() < max(cfg.min_stripe * 0.35, len(yy) * 0.27):
            continue
        pos = xx[good] + (values[good] @ offsets) / count[good]
        u, v = np.polyfit(yy[good], pos, 1)
        if abs(u - m) < 0.05:
            out.append((u, v))
        if len(out) >= 14:
            break
    return np.array(sorted(out, key=lambda p: p[0] * h / 2 + p[1]), dtype=float).reshape(-1, 2)


@dataclass
class Row:
    slope: float
    intercept: float
    points: Matrix
    height: float

    def at(self, x: float) -> float:
        return self.slope * x + self.intercept

    def crossings(self, lines: Matrix) -> Matrix:
        m, c = lines.T
        x = (m * self.intercept + c) / (1 - m * self.slope)
        return np.column_stack((x, self.slope * x + self.intercept))


def rows(white: ImageArray, turf: ImageArray, cfg: FieldSettings) -> list[Row]:
    h, w = white.shape
    _, _, stats, centers = cv2.connectedComponentsWithStats(white)
    _, _, bw, bh, area = np.asarray(stats, dtype=int).T
    # A hash is short, upright after camera orientation, and surrounded by grass.
    keep = (
        (bw >= 1)
        & (bw < 24)
        & (bh >= 4)
        & (bh < max(h * 0.115, 17))
        & (area >= 8)
        & (area < 250)
        & (area > bw * bh * 0.18)
    )
    xy = np.asarray(centers[keep], dtype=float)
    heights = bh[keep]
    ix, iy = xy.round().astype(int).T
    delta = bw[keep] // 2 + 3
    ok = (turf[iy, (ix - delta).clip(0, w - 1)] > 0) & (turf[iy, (ix + delta).clip(0, w - 1)] > 0)
    xy, heights = xy[ok][:240], heights[ok][:240]
    out = []
    # Consensus over widely separated pairs, then least-squares row refinement.
    for _ in range(5):
        if len(xy) < cfg.min_row_marks:
            break
        px, py = xy.T
        i, j = np.where((px[:, None] - px[None, :]) > w * 0.18)
        slope = (py[i] - py[j]) / (px[i] - px[j])
        valid = abs(slope) < 0.46
        if not valid.any():
            break
        c = (py[i] - slope * px[i])[valid]
        slope = slope[valid]
        residual = abs(slope[:, None] * px + c[:, None] - py)
        mask = residual < cfg.row_tolerance
        k = int(np.argmax(mask.sum(axis=1)))
        best = mask[k]
        if best.sum() < cfg.min_row_marks:
            break
        m, b = np.polyfit(px[best], py[best], 1)
        good = abs(m * px + b - py) < cfg.row_tolerance
        typical = float(np.median(heights[best]))
        use = good & (heights > typical * 0.52) & (heights < typical * 1.65)
        if use.sum() >= cfg.min_row_marks:
            m, b = np.polyfit(px[use], py[use], 1)
            out.append(Row(float(m), float(b), xy[use], typical))
        xy, heights = xy[~good], heights[~good]
    return sorted(out, key=lambda row: row.at(w / 2))
