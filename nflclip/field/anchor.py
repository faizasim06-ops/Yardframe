"""Read the tens digit, zero and directional arrow after rectifying the number band."""

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from ..frames import ImageArray
from .geometry import WIDTH, Matrix, project
from .paint import Paint

# Small shape stencils drawn for this reader, independent of any broadcast font.
STENCILS = (
    (
        "0011100",
        "0110110",
        "1100011",
        "1100011",
        "1100011",
        "1100011",
        "1100011",
        "1100011",
        "0110110",
        "0011100",
    ),
    (
        "0011100",
        "0111100",
        "0011100",
        "0011100",
        "0011100",
        "0011100",
        "0011100",
        "0011100",
        "0011100",
        "0111110",
    ),
    (
        "0111110",
        "1100111",
        "1100011",
        "0000011",
        "0000110",
        "0001100",
        "0011000",
        "0110000",
        "1100011",
        "1111111",
    ),
    (
        "0111110",
        "1100111",
        "1000011",
        "0000111",
        "0011100",
        "0000111",
        "0000011",
        "1000011",
        "1100111",
        "0111110",
    ),
    (
        "0000110",
        "0001110",
        "0011110",
        "0010110",
        "0100110",
        "1100110",
        "1111111",
        "0000110",
        "0000110",
        "0001111",
    ),
    (
        "0111111",
        "0111110",
        "0100000",
        "0100000",
        "0111110",
        "0000111",
        "0000011",
        "1000011",
        "1100111",
        "0111110",
    ),
    (
        "0111100",
        "1111110",
        "1110110",
        "0001110",
        "0001110",
        "0011000",
        "0110001",
        "0111110",
        "1111110",
        "0001100",
    ),
    (
        "0011100",
        "0111110",
        "0110111",
        "0110111",
        "0001110",
        "0001110",
        "0110111",
        "0110111",
        "0110111",
        "0111110",
    ),
    (
        "0000110",
        "0001110",
        "0001110",
        "0011110",
        "0011110",
        "0101110",
        "0111110",
        "0111110",
        "0001110",
        "0001110",
    ),
)


@dataclass
class Vote:
    origin: int
    stripe: int
    kind: str
    score: float


@lru_cache(maxsize=1)
def _stencils() -> list[ImageArray]:
    result = []
    for digit in STENCILS:
        small = np.array([list(s) for s in digit], dtype=np.uint8) * 255
        glyph = cv2.resize(small, (33, 48), interpolation=cv2.INTER_LINEAR)
        result.append(np.asarray(cv2.GaussianBlur(glyph, (5, 5), 1.5), dtype=np.uint8))
    return result


def _read(patch: ImageArray) -> tuple[int, int, float] | None:
    # In the upright crop an arrow to the right points to the increasing yard axis.
    if np.mean(patch[:, 80:120] > 128) < 0.075 or np.mean(patch[:, 31:70] > 128) < 0.065:
        return None
    blurred = cv2.GaussianBlur(patch, (5, 5), 1.4)
    stamps = _stencils()
    zero, zero_pos = cv2.minMaxLoc(
        cv2.matchTemplate(blurred[:, 74:125], stamps[0], cv2.TM_CCOEFF_NORMED)
    )[1::2]
    if zero < 0.49:
        return None
    top = zero_pos[1]
    left = max(0, top - 7)
    roi = blurred[left : top + 55, 28:73]
    scores = np.array([cv2.matchTemplate(roi, g, cv2.TM_CCOEFF_NORMED).max() for g in stamps[1:]])
    scores[1:4] = np.maximum(scores[1:4], scores[5:])
    scores = scores[:5]
    k = int(np.argmax(scores))
    if scores[k] < 0.53 or scores[k] - np.partition(scores, -2)[-2] < 0.038:
        return None
    arrows = [
        float(np.mean(patch[top + 6 : top + 24, start : start + 20] > 125)) for start in (10, 122)
    ]
    if k == 4:
        if max(arrows) > 0.21:
            return None
        return 50, 0, float(min(scores[k], zero))
    if max(arrows) < 0.15 or abs(arrows[0] - arrows[1]) < 0.12:
        return None
    return (k + 1) * 10, (-1 if arrows[0] > arrows[1] else 1), float(min(scores[k], zero))


def votes(paint: Paint, h: Matrix) -> list[Vote]:
    inverse = np.linalg.inv(h)
    height, width = paint.white.shape
    result = []
    # Numbers extend from 12 to 14 yards inward from the sidelines.
    for sign, y in [(-1, 13.0), (1, WIDTH - 13)]:
        for n in range(-35, 36, 5):
            x0, y0 = project(h, np.array([[n, y]]))[0]
            if not (0 < x0 < width and 0 < y0 < height):
                continue
            rect = np.array(
                [
                    [24 * sign, 0, 75 - 24 * sign * n],
                    [0, 24 * sign, 42 - 24 * sign * y],
                    [0, 0, 1.0],
                ]
            )
            roi = cv2.warpPerspective(paint.white, rect @ inverse, (150, 84))
            read = _read(np.asarray(roi, dtype=np.uint8))
            if read:
                yard, arrow, strength = read
                at = 10 + yard if arrow * sign <= 0 else 110 - yard
                result.append(Vote(at - n, n, "number", round(strength, 3)))
    # A goal line can be independently supported by an adjacent painted end zone.
    for n in range(-20, 21, 5):
        yy, xx = np.meshgrid(np.arange(3, 51, 0.25), np.arange(-4, 4, 0.1), indexing="ij")
        xy = project(h, np.stack([xx + n, yy], axis=-1)).round().astype(int)
        u, v = xy[:, :, 0], xy[:, :, 1]
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if np.mean(inside[:, 40]) < 0.3:
            continue
        u, v = u.clip(0, width - 1), v.clip(0, height - 1)
        field = paint.turf[v, u] > 0
        stripe = paint.white[v, u] > 0
        center = inside[:, 40]
        if np.mean(stripe[center, 38:43].any(axis=1)) < 0.55:
            continue
        for sign in (-1, 1):
            outside = (xx * sign > 0.5) & inside
            grass = (xx * sign < -0.5) & inside
            if min(outside.mean(), grass.mean()) < 0.12:
                continue
            if (
                field[outside].mean() < 0.10
                and field[grass].mean() > 0.48
                and stripe[outside].mean() < 0.45
            ):
                result.append(Vote((10 if sign < 0 else 110) - n, n, "goal", 0.65))
    return result
