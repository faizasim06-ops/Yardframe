"""Geometric route candidates from a continuous, direction-normalized receiver path."""

from bisect import bisect_left, bisect_right
from math import atan2, degrees, hypot

from ..field.geometry import MID
from ..models import PlayEvent
from .motion import Path, Stats, intervals, measure
from .window import Window


def route(w: Window, path: Path, last: int, q: float) -> Stats:
    cfg = w.cfg
    if w.first not in path:
        return {}
    run = next(intervals((i for i in path if i <= last), w.clock, cfg, path))
    end = run[-1]
    if w.clock[end] - w.clock[w.first] < cfg.min_route_s:
        return {}
    peak = max(run, key=lambda i: w.depth(path[i]))
    depth = w.depth(path[peak])
    if depth < cfg.min_route_yd:
        return {}
    q = min(q, w.direction_q, path[w.first].q, path[peak].q)
    out = {"route_depth_yd": measure(depth, q, peak, w.first)}
    if end != last:
        return out
    turns = []
    times = [w.clock[i] for i in run]
    for j in run:
        left = bisect_right(times, w.clock[j] - cfg.route_span_s) - 1
        right = bisect_left(times, w.clock[j] + cfg.route_span_s)
        if left < 0 or right == len(run):
            continue
        a, b = run[left], run[right]
        u = w.depth(path[j]) - w.depth(path[a])
        v = path[j].y - path[a].y
        x = w.depth(path[b]) - w.depth(path[j])
        y = path[b].y - path[j].y
        if (
            u <= 0
            or min(hypot(u, v) / (w.clock[j] - w.clock[a]), hypot(x, y) / (w.clock[b] - w.clock[j]))
            < cfg.route_speed_yd_s
        ):
            continue
        degrees_turned = abs(degrees(atan2(u * y - v * x, u * x + v * y)))
        turns.append((degrees_turned, a, j, b))
    if not turns:
        return out
    angle, a, j, b = max(turns)
    direction = degrees(
        atan2(path[end].y - path[w.first].y, w.depth(path[end]) - w.depth(path[w.first]))
    )
    inward = (path[end].y - path[j].y) * (MID - path[w.first].y) > 0
    kind = None
    q = min(q, path[a].q, path[j].q, path[b].q, path[end].q)
    if angle >= cfg.route_break_deg:
        out["break_deg_s"] = measure(angle * 2 / (w.clock[b] - w.clock[a]), q, b, a)
        if angle >= cfg.route_return_deg and w.depth(path[end]) < depth:
            kind = "curl"
        elif angle >= cfg.route_cross_deg:
            kind = "in" if inward else "out"
        elif inward:
            kind = "slant" if w.depth(path[j]) <= cfg.short_break_yd else "post"
        else:
            kind = "corner"
    elif abs(direction) < cfg.route_break_deg and depth >= cfg.vertical_depth_yd:
        kind = "go"
    elif abs(direction) >= cfg.route_break_deg and inward:
        kind = "slant"
    if kind:
        out["route_candidate"] = measure(kind, q, end, w.first)
    return out


def routes(w: Window, release: PlayEvent, catch: PlayEvent | None, blockers: list[str]) -> None:
    last = catch.frame if catch else release.frame
    for k, team in w.teams.items():
        if team != w.offense or k == release.track_id or k in blockers:
            continue
        evidence = min(release.confidence, w.tracks[k].team_confidence or 0.0)
        result = route(w, w.paths[k], last, evidence)
        w.stats[k].update(result)
