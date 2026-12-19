"""Nearest visible defender, pocket space and position-based line matchups."""

from statistics import median

from ..models import PlayEvent
from .motion import intervals, measure
from .window import Window


def separation(w: Window, receiver: str, e: PlayEvent, q: float) -> None:
    key = f"separation_at_{e.kind}_yd"
    result = w.nearest(receiver, e.frame, min(e.confidence, q))
    if result and result.peer_id:
        defender = result.peer_id
        w.stats[receiver][key] = result
        w.matchups[defender][receiver][f"separation_allowed_at_{e.kind}_yd"] = result.model_copy(
            update={"peer_id": receiver}
        )


def pocket(w: Window, qb: str, release: PlayEvent) -> None:
    assert w.snap
    snap = w.snap
    q = min(snap.confidence, release.confidence)
    elapsed = measure(w.clock[release.frame] - w.clock[snap.frame], q, release.frame, snap.frame)
    w.summary["time_to_throw_s"] = elapsed
    w.stats[qb]["time_to_throw_s"] = elapsed
    for i in range(w.first, release.frame + 1):
        near = w.nearest(qb, i, q)
        if near:
            w.space.append(near)
    if not w.space:
        w.notes.append("No supported quarterback-to-defender distances.")
        return
    tight = min(w.space, key=lambda m: float(m.value))
    w.summary["minimum_pocket_space_yd"] = tight
    w.stats[qb]["minimum_pocket_space_yd"] = tight
    inside = {m.frame: m for m in w.space if float(m.value) <= w.cfg.pressure_radius_yd}
    # Two different defenders briefly flashing inside the radius do not make one rush.
    crossings = (
        w.sustained(i for i, m in inside.items() if m.peer_id == peer)
        for peer in {m.peer_id for m in inside.values()}
    )
    first = min((i for i in crossings if i is not None), default=None)
    if first is None:
        w.notes.append("No sustained pressure crossing confirmed in the available frames.")
        return
    sample = inside[first]
    continuous = next(intervals((m.frame for m in w.space), w.clock, w.cfg))
    known = continuous[0] == w.first and first in continuous and first > w.first
    key = "time_to_pressure_s" if known else "first_observed_pressure_s"
    if not known:
        w.notes.append("Incomplete pocket history. Pressure may have started earlier.")
    w.summary[key] = measure(
        w.clock[first] - w.clock[w.first], sample.confidence, first, w.first, sample.peer_id
    )
    w.stats[qb][key] = w.summary[key]


def line(w: Window, qb: str) -> tuple[list[str], list[str]]:
    """Candidate roles based on pre-rush alignment. An edge player can be a tight end."""
    cfg = w.cfg
    start = {
        k: path[w.first]
        for k, path in w.paths.items()
        if w.first in path and k in w.teams and k != qb
    }
    front = [
        k
        for k, p in start.items()
        if w.teams[k] == w.offense and -cfg.line_depth_yd <= w.depth(p) <= 0
    ]
    if not front:
        return [], []
    # Locate the densest cluster of up to five offensive players at the line.
    cluster = min(
        (
            [k for k in front if abs(start[k].y - start[a].y) <= cfg.line_half_width_yd]
            for a in front
        ),
        key=lambda group: (
            -len(group),
            max(start[k].y for k in group) - min(start[k].y for k in group),
        ),
    )
    center = median(start[k].y for k in cluster)
    blockers = sorted(cluster, key=lambda k: abs(start[k].y - center))[:5]
    rushers = [
        k
        for k, p in start.items()
        if w.teams[k] != w.offense
        and 0 <= w.depth(p) <= cfg.line_depth_yd
        and abs(p.y - center) <= cfg.line_half_width_yd + cfg.engagement_yd
    ]
    return blockers, rushers


def rush(w: Window, qb: str, release: PlayEvent, blockers: list[str], rushers: list[str]) -> None:
    assert w.snap
    cfg = w.cfg
    for defender in rushers:
        path = w.paths[defender]
        q = min(
            w.direction_q,
            w.snap.confidence,
            release.confidence,
            path[w.first].q,
            w.tracks[defender].team_confidence or 0.0,
        )
        times = [i for i in path if i <= release.frame]
        initial = next(intervals(times, w.clock, cfg, path))
        crossed = w.sustained(i for i in initial if w.depth(path[i]) < 0)
        if crossed is not None:
            w.stats[defender]["time_past_line_s"] = measure(
                w.clock[crossed] - w.clock[w.first], min(q, path[crossed].q), crossed, w.first
            )
        pairs = [(path[i].distance(w.paths[qb][i]), i) for i in times if i in w.paths[qb]]
        if pairs:
            distance, i = min(pairs)
            w.stats[defender]["closest_qb_yd"] = measure(
                distance, min(q, path[i].q, w.paths[qb][i].q, w.pair_q(qb, defender)), i, peer=qb
            )
        for blocker in blockers:
            other = w.paths[blocker]
            shared = [i for i in times if i in other and i in w.paths[qb]]
            engaged = w.sustained(
                i for i in shared if path[i].distance(other[i]) <= cfg.engagement_yd
            )
            if engaged is None:
                continue
            run = next(intervals((i for i in shared if i >= engaged), w.clock, cfg))
            # Passing behind the blocker only counts while also closer to the passer.
            beat = w.sustained(
                i
                for i in run
                if w.depth(path[i]) + cfg.beat_margin_yd < w.depth(other[i])
                and path[i].distance(w.paths[qb][i]) < other[i].distance(w.paths[qb][i])
            )
            attack = w.matchups[defender][blocker]
            protect = w.matchups[blocker][defender]
            evidence = min(q, w.pair_q(blocker, defender), path[engaged].q, other[engaged].q)
            for side, peer in ((attack, blocker), (protect, defender)):
                side["engagement_s"] = measure(
                    w.clock[engaged] - w.clock[w.first], evidence, engaged, w.first, peer
                )
            if beat is not None:
                dt = w.clock[beat] - w.clock[w.first]
                score = min(evidence, path[beat].q, other[beat].q, w.paths[qb][beat].q)
                protect["beaten_after_snap_s"] = measure(dt, score, beat, w.first, defender)
                attack["beat_blocker_s"] = measure(dt, score, beat, w.first, blocker)
                protect["beaten"] = measure(True, score, beat, engaged, defender)
                attack["won_within_window"] = measure(
                    dt <= cfg.win_window_s, score, beat, engaged, blocker
                )
            else:
                if run[-1] == release.frame:
                    protect["beaten"] = measure(False, evidence, run[-1], engaged, defender)
                if w.clock[run[-1]] - w.clock[w.first] >= cfg.win_window_s:
                    attack["won_within_window"] = measure(
                        False, evidence, run[-1], engaged, blocker
                    )
