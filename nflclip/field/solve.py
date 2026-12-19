"""Resolve the one-yard hash lattice, then constrain its projective fit by the long stripes."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..settings import FieldSettings
from .geometry import MID, ROWS, Matrix, project
from .paint import Paint, Row, rows, stripes


@dataclass
class Fit:
    matrix: Matrix
    marks: int
    stripes: int
    error: float
    quality: float
    view: str


def _solve(world: Matrix, image: Matrix, major: Matrix, numbers: Matrix) -> Matrix | None:
    # Two equations per point, one equation per arbitrary location on each stripe.
    plane = np.column_stack((world, np.ones(len(world))))
    z = np.zeros_like(plane)
    px, py = image.T
    ex = np.hstack((plane, z, -px[:, None] * world))
    ey = np.hstack((z, plane, -py[:, None] * world))
    x = np.repeat(numbers, 2)
    y = np.tile([MID - 12, MID + 12], len(numbers))
    line = np.column_stack((x, y, np.ones(len(x))))
    m, c = np.repeat(major, 2, axis=0).T
    el = np.hstack((line, -m[:, None] * line, -c[:, None] * line[:, :2]))
    A = np.vstack((ex, ey, el))
    b = np.r_[px, py, c]
    sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank < 8:
        return None
    return np.r_[sol, 1.0].reshape(3, 3)


def _pair(pair: tuple[Row, Row], lines: Matrix, cfg: FieldSettings, view: str) -> Fit | None:
    far, near = pair
    # Use the vanishing point of the hash rows to linearize distances along each row.
    # Dividing x by the row separation evaluated at x also handles a point at infinity.
    crossings = np.stack([row.crossings(lines)[:, 0] for row in pair])
    if len(lines) < 2 or not np.isfinite(crossings).all():
        return None
    i, j = np.triu_indices(len(lines), 1)
    delta = (crossings[:, j] - crossings[:, i]).mean(axis=0) / 5
    valid = (delta >= cfg.min_spacing) & (delta <= cfg.max_spacing)
    if not valid.any():
        return None
    i, j = i[valid], j[valid]
    start = crossings[:, i].T
    end = crossings[:, j].T
    slope = near.slope - far.slope
    offset = near.intercept - far.intercept
    # A dash at image position x is in units of yards relative to seed stripe i.
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = 5 * (end * slope + offset) / (end - start)
        raw = []
        for k, row in enumerate(pair):
            x = row.points[:, 0][None, :]
            raw.append((x - start[:, k, None]) * scale[:, k, None] / (x * slope + offset))
        u = (
            (crossings.T[None, :, :] - start[:, None, :])
            * scale[:, None, :]
            / (crossings.T[None, :, :] * slope + offset)
        )
    long = u.mean(axis=2)
    n = 5 * np.rint(long / 5)
    ok = (abs(long - n) < 0.18) & (abs(u[:, :, 0] - u[:, :, 1]) < 0.18)
    good = [(abs(a - np.rint(a)) < 0.16) & (np.rint(a) % 5 != 0) for a in raw]
    scores = good[0].sum(axis=1) + good[1].sum(axis=1) + 2 * ok.sum(axis=1)
    # Keep the origin close to the middle of the observations for numerical stability.
    winner = int(np.argmax(scores))
    strong = ok[winner]
    num = n[winner, strong]
    if len(set(num)) < 2:
        return None
    line_set = lines[strong]
    _, unique = np.unique(num, return_index=True)
    numbers = num[unique]
    line_set = line_set[unique]
    X: list[tuple[float, float]] = []
    Y: list[Matrix] = []
    for k, row in enumerate(pair):
        g = good[k][winner]
        xs = np.rint(raw[k][winner, g])
        _, unique = np.unique(xs, return_index=True)
        xs = xs[unique]
        if len(xs) < cfg.min_row_marks:
            return None
        X.extend(zip(xs, np.full(len(xs), ROWS[k]), strict=True))
        Y.extend(row.points[g][unique])
    world = np.array(X)
    image = np.array(Y)
    if len(world) < cfg.min_marks or np.ptp(world[:, 0]) < cfg.min_span:
        return None
    origin = 5 * np.rint(np.median(world[:, 0]) / 5)
    world[:, 0] -= origin
    numbers -= origin
    for iteration in range(3):
        h = _solve(world, image, line_set, numbers)
        if h is None or abs(np.linalg.det(h)) < 1e-6:
            return None
        err = np.linalg.norm(project(h, world) - image, axis=1)
        keep = err < max(cfg.max_error * 1.5, np.median(err) * 2.5)
        if keep.all() or iteration == 2:
            break
        image, world = image[keep], world[keep]
        if len(world) < cfg.min_marks:
            return None
    if h is None or min(np.sum(world[:, 1] == y) for y in ROWS) < cfg.min_row_marks:
        return None
    error = float(np.sqrt(np.mean(err**2)))
    if not np.isfinite(error) or error > cfg.max_error:
        return None
    h = h / h[2, 2]
    basis = project(h, np.array([[0, MID], [1, MID], [0, MID + 1]], float))
    dx, dy = basis[1:] - basis[0]
    if dx[0] < cfg.min_spacing * 0.65 or dy[1] < 2 or dx[0] * dy[1] <= dx[1] * dy[0]:
        return None
    geometry = min(1.0, np.ptp(world[:, 0]) / cfg.full_span)
    count = min(1.0, len(world) / cfg.full_marks)
    support = min(1.0, len(numbers) / cfg.full_stripes)
    components = (geometry, count, support, max(0.0, 1 - error / cfg.max_error))
    quality = float(np.dot(cfg.quality_weights, components))
    if quality < cfg.min_quality:
        return None
    return Fit(h, len(world), len(numbers), round(error, 3), round(float(quality), 4), view)


def detect_grid(paint: Paint, cfg: FieldSettings) -> Fit | None:
    results = []
    for rotate in (False, True):
        w, t = paint.white, paint.turf
        if rotate:
            w, t = np.rot90(w, -1).copy(), np.rot90(t, -1).copy()
        h, width = w.shape
        candidates = rows(w, t, cfg)
        pairs = []
        for a, b in combinations(candidates, 2):
            gap = b.at(width / 2) - a.at(width / 2)
            if not 4 * max(a.height, b.height) < gap < 17 * max(a.height, b.height):
                continue
            if min(b.at(x) - a.at(x) for x in (0, width)) < h * 0.04:
                continue
            if gap < h * 0.09 or gap > h * 0.65:
                continue
            pairs.append((a, b))
        if not pairs:
            continue
        major = stripes(w, t, cfg)
        for pair in pairs:
            fit = _pair(pair, major, cfg, "end_zone" if rotate else "sideline")
            if fit:
                if rotate:
                    fit.matrix = np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1.0]]) @ fit.matrix
                results.append(fit)
    return max(results, key=lambda f: f.quality) if results else None
