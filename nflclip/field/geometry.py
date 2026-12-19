"""Planar geometry in yards. Homographies map (length, width) to display pixels."""

import cv2
import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float64]
WIDTH = 160 / 3
LENGTH = 120.0
# NFL field dimensions. Hash marks extend two feet out from the inbounds edge.
HASH = (70.75 - 1) / 3
ROWS = (HASH, WIDTH - HASH)
MID = WIDTH / 2


def project(h: Matrix, points: Matrix) -> Matrix:
    """Vectorized homogeneous division. Points on the horizon have no finite image."""
    a = points @ h[:2, :2].T + h[:2, 2]
    w = points @ h[2, :2] + h[2, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(abs(w[..., None]) > 1e-8, a / w[..., None], np.nan)


def translate(dx: float, dy: float = 0.0) -> Matrix:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def homography(world: Matrix, image: Matrix) -> Matrix | None:
    if len(world) < 4 or len(world) != len(image) or not np.isfinite([world, image]).all():
        return None
    h, _ = cv2.findHomography(world, image, 0)
    if (
        h is None
        or not np.isfinite(h).all()
        or abs(np.linalg.det(np.asarray(h, dtype=float))) < 1e-7
    ):
        return None
    return np.asarray(h, dtype=float)
