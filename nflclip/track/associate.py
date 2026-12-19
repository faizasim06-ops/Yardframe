"""Shot-local, two-pass association with motion and short-term appearance memory."""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..detect.appearance import Vector
from ..detect.field import Observation
from ..settings import TrackingSettings
from ..teams.colors import Uniforms


def overlap(a: Vector, b: Vector) -> Vector:
    """All pairwise IoUs for arrays of xyxy boxes."""
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    both = np.maximum(0, hi - lo).prod(axis=-1)
    areas_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    areas_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return both / np.maximum(areas_a[:, None] + areas_b[None, :] - both, 1)


@dataclass
class Hit:
    frame: int
    time: float
    obs: Observation
    affinity: float


@dataclass
class Chain:
    hits: list[Hit]
    box: Vector
    signature: Vector
    side: float = 0.0
    velocity: Vector = field(default_factory=lambda: np.zeros(2))

    def predict(self, transform: Vector, dt: float) -> None:
        scale = np.linalg.norm(transform[0, :2])
        center = (self.box[2:] + self.box[:2]) / 2
        half = (self.box[2:] - self.box[:2]) * scale / 2
        self.velocity = transform[:, :2] @ self.velocity
        center = transform[:, :2] @ center + transform[:, 2] + self.velocity * dt
        self.box = np.r_[center - half, center + half]

    def update(self, hit: Hit, cfg: TrackingSettings, side: float) -> None:
        dt = hit.time - self.hits[-1].time
        box = np.asarray(hit.obs.person.box)
        delta = (box - self.box).reshape(2, 2).mean(axis=0)
        gain = cfg.velocity_gain * min(1.0, hit.obs.person.score / cfg.high_score)
        self.velocity += gain * delta / dt
        if hit.obs.person.score >= cfg.high_score:
            self.side += (side - self.side) / min(cfg.memory_samples, len(self.hits) + 1)
            self.signature = (1 - gain) * self.signature + gain * hit.obs.look.signature
        self.box = box
        self.hits.append(hit)


def costs(
    chains: list[Chain], obs: list[Observation], now: float, cfg: TrackingSettings, sides: Vector
) -> Vector:
    a = np.array([t.box for t in chains])
    b = np.array([o.person.box for o in obs])
    iou = overlap(a, b)
    centers = (a[:, None, :2] + a[:, None, 2:] - b[None, :, :2] - b[None, :, 2:]) / 2
    size = np.maximum((a[:, 3] - a[:, 1])[:, None], (b[:, 3] - b[:, 1])[None, :])
    dist = np.linalg.norm(centers, axis=2) / size
    features = np.array([t.signature for t in chains])[:, None, :]
    matches = np.array([o.look.signature for o in obs])[None, :, :]
    # Lab differences in torso, helmet and pants. Chroma carries more evidence
    # than a lighting change. Downweight contaminated crops during close contact.
    scale = np.array(cfg.signature_scale)
    look = np.linalg.norm((features - matches) / scale, axis=2).clip(0, 1)
    gap = np.array([now - t.hits[-1].time for t in chains])[:, None] / cfg.max_lost_seconds
    radius = cfg.max_center_shift * (1 + gap)
    app = cfg.appearance_weight
    pos = cfg.position_weight
    cost = (1 - app - pos) * (1 - iou) + pos * (dist / radius) + app * look + gap * cfg.age_penalty
    history = np.array([t.side for t in chains])[:, None]
    cost += cfg.team_conflict_cost * np.maximum(0, -history * sides[None, :])
    cost[
        (dist > radius) | ((look >= cfg.max_appearance_cost) & (iou < cfg.min_recovery_overlap))
    ] = 2
    return cost


class Tracker:
    """Use high scores for births. Weak observations can rescue an existing ID."""

    def __init__(self, cfg: TrackingSettings, uniforms: Uniforms | None = None):
        self.uniforms = uniforms
        self.cfg = cfg
        self.chains: list[Chain] = []
        self.active: list[Chain] = []
        self.last: float | None = None

    def step(self, i: int, now: float, obs: list[Observation], motion: Vector | None) -> None:
        cfg = self.cfg
        dt = now - self.last if self.last is not None else 0
        self.last = now
        self.active = [t for t in self.active if now - t.hits[-1].time <= cfg.max_lost_seconds]
        transform = motion if motion is not None else np.eye(2, 3)
        for t in self.active:
            t.predict(transform, dt)
        sides: Vector = np.zeros(len(obs))
        if self.uniforms and obs:
            sides = self.uniforms.project(np.array([o.look.signature for o in obs]))
        remaining = self.active.copy()
        used = set()
        for strong, limit in ((True, cfg.max_match_cost), (False, cfg.max_weak_cost)):
            group = [j for j, o in enumerate(obs) if (o.person.score >= cfg.high_score) == strong]
            if not group or not remaining:
                continue
            matrix = costs(remaining, [obs[j] for j in group], now, cfg, sides[group])
            # Leave an unmatched option per row so invalid pairs never steal valid matches.
            choices = np.c_[matrix, np.full((len(remaining), len(remaining)), limit)]
            rows, cols = linear_sum_assignment(choices)
            matched = set()
            for row, col in zip(rows, cols, strict=True):
                if col >= len(group) or matrix[row, col] >= limit:
                    continue
                j = group[col]
                remaining[row].update(Hit(i, now, obs[j], 1 - matrix[row, col]), cfg, sides[j])
                used.add(j)
                matched.add(row)
            remaining = [t for n, t in enumerate(remaining) if n not in matched]
        occupied = [obs[j].person.box for j in used]
        for j, o in enumerate(obs):
            if j in used or not o.on_field or o.person.score < cfg.birth_score:
                continue
            box = np.array(o.person.box)
            if occupied and overlap(np.array(occupied), box[None, :]).max() > cfg.overlap_limit:
                continue
            chain = Chain([Hit(i, now, o, 1.0)], box, o.look.signature, side=sides[j])
            self.active.append(chain)
            self.chains.append(chain)
            occupied.append(o.person.box)

    def confirmed(self) -> list[Chain]:
        return [
            t
            for t in self.chains
            if len(t.hits) >= self.cfg.confirmation
            and sum(h.obs.person.score >= self.cfg.high_score for h in t.hits) >= 2
        ]
