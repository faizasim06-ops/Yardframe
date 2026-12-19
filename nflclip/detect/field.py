"""Filter people in screen space. No yard coordinates or field calibration here."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from ..frames import ImageArray
from ..models import Box
from ..settings import Settings, TrackingSettings
from .appearance import Look, describe
from .people import Candidate


@dataclass(frozen=True)
class Observation:
    person: Candidate
    look: Look
    on_field: bool


def _bounds(hsv: ImageArray, turf: NDArray[np.bool_], cfg: TrackingSettings) -> tuple[int, int]:
    """Use long, thick strips of white paint with a drop in turf beyond them.

    An end-zone angle has several horizontal yard lines. Thin stripes surrounded
    by turf on both sides must not remove half the field.
    """
    height = turf.shape[0]
    white = cv2.inRange(hsv, np.array((0, 0, 146)), np.array((180, 65, 255)))
    row = np.mean(white > 0, axis=1) > cfg.sideline_width
    runs = np.where(np.diff(np.r_[0, row, 0]))[0].reshape(-1, 2)
    top, bottom = 0, height
    for y, r in runs:
        if r - y < max(2, cfg.min_boundary_thickness * height):
            continue
        before = float(np.mean(turf[: max(1, y)]))
        after = float(np.mean(turf[min(r, height - 1) :]))
        if before < cfg.outside_turf and after > before + cfg.min_turf_difference:
            top = int(r)
        if after < cfg.outside_turf and before > after + cfg.min_turf_difference:
            bottom = int((y + r) / 2)
            break
    return top, bottom


def observe(
    frame: ImageArray,
    small: ImageArray,
    people: tuple[Candidate, ...],
    graphics: tuple[Box, ...],
    cfg: Settings,
) -> list[Observation]:
    scene, tc = cfg.analysis, cfg.tracking
    h, w = frame.shape[:2]
    sh, sw = small.shape[:2]
    hsv = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2HSV), dtype=np.uint8)
    grass = cv2.inRange(hsv, np.array(scene.turf_min_hsv), np.array(scene.turf_max_hsv))
    top, bottom = _bounds(hsv, grass > 0, tc)
    # A painted end zone may be a large connected region of blue or other saturated paint.
    paint = cv2.inRange(hsv, np.array((0, 80, 38)), np.array((180, 255, 205)))
    paint[grass > 0] = 0
    surface = grass.copy()
    for contour in cv2.findContours(paint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour) >= tc.min_paint_area * sw * sh:
            cv2.drawContours(surface, [contour], -1, 255, -1)
    surface[:top] = 0
    surface[bottom:] = 0
    accepted = []
    for person in people:
        x, y, r, b = person.box
        height = b - y
        cx = (x + r) / 2
        if not tc.min_height * h <= height <= tc.max_height * h or r - x < 2 or height < 2:
            continue
        if (r - x) / height > tc.max_aspect or (y <= 1 and height < h * 0.095):
            continue
        if any(left <= cx <= right and a <= b <= d for left, a, right, d in graphics):
            continue
        foot = round(b * sh / h)
        if foot < top - height * sh / h * 0.10 or foot > bottom:
            continue
        # Support around the feet includes gaps to either side of crouched linemen.
        pad = tc.support_pad * height
        region = surface[
            max(0, round((b - pad / 2) * sh / h)) : round((b + pad) * sh / h),
            max(0, round((x - pad) * sw / w)) : round((r + pad) * sw / w),
        ]
        support = cv2.countNonZero(region) / region.size if region.size else 0.0
        if support < tc.min_turf / 3:
            continue
        accepted.append(Observation(person, describe(frame, person, scene), support >= tc.min_turf))
    return accepted
