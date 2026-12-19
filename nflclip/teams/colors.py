"""Shot-local, two-cluster kit model in Lab space. Never infer franchise names."""

from dataclasses import dataclass

import numpy as np
from scipy.cluster.vq import kmeans2

from ..detect.appearance import Vector
from ..detect.field import Observation
from ..settings import TrackingSettings


@dataclass
class Uniforms:
    centers: Vector
    weights: Vector

    def project(self, signatures: Vector) -> Vector:
        """-1 at the darker prototype, +1 at the lighter. Zero means ambiguous."""
        direction = self.centers[1] - self.centers[0]
        centered = signatures * self.weights - self.centers.mean(axis=0)
        return np.clip(2 * (centered @ direction) / (direction @ direction), -1, 1)

    def palette(self) -> dict[str, str]:
        # Pick restrained, high-contrast swatches. Avoid red and green for team IDs.
        tones = (self.centers / self.weights).reshape(2, 3, 3)
        result = {}
        for key, values in zip(("A", "B"), tones, strict=True):
            a, b = values[0, 1:] - 128
            if key == "B" and np.hypot(a, b) < 13:
                result[key] = "#f2f6fc"
            elif b > 3 or (values[1, 2] > 138 and a > 1):
                result[key] = "#ffbb75"
            elif b < -5:
                result[key] = "#74bfff"
            else:
                result[key] = "#b8afff"
        if result["A"] == result["B"]:
            result["B"] = "#f2f6fc"
        return result


def fit(samples: list[Observation], cfg: TrackingSettings) -> Uniforms | None:
    data = np.array(
        [
            o.look.signature
            for o in samples
            if o.person.score >= cfg.birth_score and not o.person.official and o.on_field
        ]
    )
    if len(data) < 2 * cfg.confirmation:
        return None
    weights = np.array(cfg.color_weights)
    values = data * weights
    # Deterministic seeds on the principal color axis also work for equal-luminance kits.
    axis = np.linalg.eigh(np.cov(values.T))[1][:, -1]
    ordered = values[np.argsort(values @ axis)]
    n = max(1, len(ordered) // 4)
    seeds = np.array([ordered[:n].mean(axis=0), ordered[-n:].mean(axis=0)])
    if np.linalg.norm(seeds[0] - seeds[1]) < cfg.min_cluster_distance:
        return None
    centers, labels = kmeans2(values, seeds, minit="matrix")
    if min(np.bincount(labels, minlength=2)) < cfg.confirmation:
        return None
    if np.linalg.norm(centers[0] - centers[1]) < cfg.min_cluster_distance:
        return None
    return Uniforms(centers[np.argsort(centers[:, 0])], weights)
