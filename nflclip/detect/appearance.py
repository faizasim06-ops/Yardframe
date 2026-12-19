"""Jersey, equipment and stripe evidence from a small normalized person crop."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from ..frames import ImageArray
from ..settings import SceneSettings
from .people import Candidate

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Look:
    jersey: Vector
    signature: Vector
    stripes: float


def stripe_score(crop: ImageArray) -> float:
    """Repeated light/dark transitions on the shirt plus dark pants.

    Test three orientations so a leaning official can still register. Numbering can
    have sharp edges too, so require alternating edges across multiple rows.
    """
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    pants = gray[25:37, 6:26]
    dark = float(np.mean(pants < 105))
    if dark < 0.23:
        return 0.0
    best = 0.0
    for angle in (0, -25, 25):
        rotated = cv2.warpAffine(gray, cv2.getRotationMatrix2D((16, 15), angle, 1), (32, 48))
        shirt = rotated[9:21, 6:26].astype(float)
        # Compare 2-pixel bands, allowing a small tilt in each stripe.
        dx = np.diff(shirt[:, ::2], axis=1)
        transitions = np.minimum((dx > 45).sum(axis=1), (dx < -45).sum(axis=1))
        direction = np.abs(np.diff(shirt, axis=1)).mean() / (
            np.abs(np.diff(shirt, axis=0)).mean() + 1
        )
        best = max(best, float(np.mean(transitions >= 2)) * min(1.0, direction / 1.25))
    return best * min(1.0, dark / 0.48)


def describe(frame: ImageArray, candidate: Candidate, scene: SceneSettings) -> Look:
    x, y, r, b = (round(v) for v in candidate.box)
    crop = np.asarray(
        cv2.resize(frame[y:b, x:r], (32, 48), interpolation=cv2.INTER_AREA), dtype=np.uint8
    )
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    turf = cv2.inRange(hsv, np.array(scene.turf_min_hsv), np.array(scene.turf_max_hsv)) > 0
    lab = np.asarray(cv2.cvtColor(crop, cv2.COLOR_BGR2LAB), dtype=np.uint8)
    # Color distributions carry jersey and helmet evidence through a short occlusion.
    # Keep different areas separate so a white jersey + dark pants differs from its inverse.
    bands = []
    for start, stop in ((1, 10), (9, 21), (23, 35)):
        roi = lab[start:stop, 6:26]
        pixels = roi[~turf[start:stop, 6:26]]
        if len(pixels) < 10:
            pixels = roi.reshape(-1, 3)
        bands.append(pixels.mean(axis=0))
    torso = lab[8:21, 6:26]
    cloth = torso[~turf[8:21, 6:26]]
    if len(cloth) < 10:
        cloth = torso.reshape(-1, 3)
    # Extra sensitivity to chroma makes blue and white distinguishable even in shade.
    jersey = np.median(cloth, axis=0)
    jersey = 0.6 * jersey + 0.4 * bands[1]
    signature = np.concatenate((jersey, bands[0], bands[2])).astype(float)
    return Look(jersey, signature, stripe_score(crop))
