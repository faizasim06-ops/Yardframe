"""Sparse optical flow on background features, with a robust similarity transform."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy.typing import NDArray

from ..frames import ImageArray
from ..models import Box
from ..settings import TrackingSettings


@dataclass
class Background:
    gray: ImageArray
    mask: ImageArray
    scale: float

    @classmethod
    def make(cls, small: ImageArray, scale: float, exclude: list[Box]) -> "Background":
        gray = np.asarray(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), dtype=np.uint8)
        mask = np.full_like(gray, 255)
        for box in exclude:
            x, y, r, b = (round(v * scale) for v in box)
            cv2.rectangle(mask, (x - 2, y - 2), (r + 2, b + 2), 0, -1)
        return cls(gray, mask, scale)


def estimate(
    prev: Background, current: Background, cfg: TrackingSettings
) -> NDArray[np.float64] | None:
    pts = cv2.goodFeaturesToTrack(
        prev.gray, cfg.corners, cfg.corner_quality, cfg.corner_spacing, mask=prev.mask
    )
    if pts is None or len(pts) < cfg.min_inliers:
        return None
    ends, valid, _ = cv2.calcOpticalFlowPyrLK(prev.gray, current.gray, pts, np.empty_like(pts))
    if ends is None or valid is None:
        return None
    h, w = current.gray.shape
    x, y = ends.reshape(-1, 2).round().astype(int).T
    good = valid.ravel().astype(bool) & (x >= 0) & (y >= 0) & (x < w) & (y < h)
    good &= current.mask[y.clip(0, h - 1), x.clip(0, w - 1)] > 0
    if good.sum() < cfg.min_inliers:
        return None
    transform, support = cv2.estimateAffinePartial2D(
        pts[good], ends[good], method=cv2.RANSAC, ransacReprojThreshold=cfg.ransac_pixels
    )
    if transform is None or support.sum() < cfg.min_inliers or support.mean() < cfg.min_support:
        return None
    if abs(np.linalg.norm(transform[0, :2]) - 1) > cfg.max_scale_change:
        return None
    if np.linalg.norm(transform[:, 2]) > max(h, w) * cfg.max_pan:
        return None
    fitted = np.asarray(transform, dtype=float)
    fitted[:, 2] /= current.scale
    return fitted
