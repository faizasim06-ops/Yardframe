"""Ball-carrier progress and defender pursuit on jointly observed intervals."""

from ..models import PlayEvent
from .motion import MPH, intervals, measure
from .window import Window


def expectation(w: Window, event: PlayEvent, runner: str) -> None:
    """An explicit lane-count baseline at the exchange, in yards relative to scrimmage."""
    cfg = w.cfg
    i = event.frame
    carrier = w.paths[runner].get(i)
    if not carrier:
        return
    visible = {k: path[i] for k, path in w.paths.items() if i in path and k in w.teams}
    defenders = [k for k in visible if w.teams[k] != w.teams[runner]]
    if len(defenders) < cfg.min_defenders:
        return
    lane = {
        k
        for k, p in visible.items()
        if k not in {runner, event.other_track_id}
        and abs(p.y - carrier.y) <= cfg.lane_half_width_yd
        and 0 < w.depth(p) - w.depth(carrier) <= cfg.lane_lookahead_yd
    }
    blocks = {k for k in lane if w.teams[k] == w.teams[runner]}
    threats = set(defenders) & lane
    if not blocks or not threats:
        return
    free = [
        k
        for k in threats
        if all(visible[k].distance(visible[b]) > cfg.engagement_yd for b in blocks)
    ]
    q = min(
        w.direction_q,
        event.confidence,
        carrier.q,
        *(min(visible[k].q, w.tracks[k].team_confidence or 0.0) for k in lane),
    )
    base = (
        cfg.base_gain_yd
        + cfg.blocker_credit_yd * len(blocks)
        - cfg.free_defender_cost_yd * len(free)
    )
    stats = w.stats[runner]
    stats["lane_blockers"] = measure(float(len(blocks)), q, i)
    stats["lane_free_defenders"] = measure(float(len(free)), q, i)
    stats["expected_gain_yd"] = measure(base, q, i)


def pursuit(
    w: Window, runner: str, defender: str, first: int, last: int, q: float, carrying: bool
) -> int | None:
    """Signed gap change includes the runner. Alignment uses only the defender's movement."""
    cfg = w.cfg
    a, b = w.paths[runner], w.paths[defender]
    gap = {i: a[i].distance(b[i]) for i in a if first <= i <= last and i in b}
    runs = list(intervals(gap, w.clock, cfg))
    if not runs:
        return None
    candidates = [
        r
        for r in runs
        if w.clock[r[-1]] - w.clock[r[0]] >= cfg.pursuit_s
        and min(gap[i] for i in r) <= cfg.pursuit_radius_yd
    ]
    label = "carrier" if carrying else "target"
    if candidates:
        run = min(candidates, key=lambda r: min(gap[i] for i in r))
        # Stop measuring at first close approach. Do not include motion after a collision.
        stop = next((i for i in run if gap[i] <= cfg.contact_yd), run[-1])
        start = run[0]
        dt = w.clock[stop] - w.clock[start]
        if dt >= cfg.pursuit_s:
            confidence = min(q, *(min(a[i].q, b[i].q) for i in run if i <= stop))
            metrics = w.matchups[defender][runner]
            metrics[f"{label}_closing_mph"] = measure(
                (gap[start] - gap[stop]) * MPH / dt, confidence, stop, start, runner
            )
            if carrying:
                direct = travel = 0.0
                for j in range(start, stop):
                    dx = b[j + 1].x - b[j].x
                    dy = b[j + 1].y - b[j].y
                    travel += b[j].distance(b[j + 1])
                    if gap[j]:
                        direct += (dx * (a[j].x - b[j].x) + dy * (a[j].y - b[j].y)) / gap[j]
                if travel >= dt * cfg.stationary_yd_s:
                    metrics["pursuit_alignment"] = measure(
                        direct / travel, confidence, stop, start, runner
                    )
    if not carrying:
        return None
    contact = w.sustained(i for i in gap if gap[i] <= cfg.contact_yd)
    if contact is None:
        return None
    metrics = w.matchups[defender][runner]
    confidence = min(q, a[contact].q, b[contact].q)
    metrics["possible_contact_s"] = measure(
        w.clock[contact] - w.clock[w.first], confidence, contact, w.first, runner
    )
    continuous = next(r for r in runs if contact in r)
    escaped = w.sustained(
        i
        for i in continuous
        if w.clock[i] - w.clock[contact] >= cfg.miss_followup_s
        and gap[i] >= cfg.escaped_yd
        and a[i].distance(a[contact]) >= cfg.escaped_yd
    )
    if escaped is not None and escaped < last:
        metrics["possible_missed_tackle"] = measure(
            True, min(confidence, a[escaped].q, b[escaped].q), escaped, contact, runner
        )
    return contact


def carrier(w: Window, event: PlayEvent) -> None:
    runner = event.track_id
    if not runner or runner not in w.teams or w.teams[runner] != w.offense:
        w.notes.append("Carrier identity or team is uncertain.")
        return
    path = w.paths[runner]
    if event.kind == "handoff" and w.dx and w.direction_q >= w.cfg.min_confidence:
        expectation(w, event, runner)
    fumble = w.event("fumble")
    terminal = fumble or w.end
    last = terminal.frame if terminal else w.stop - 1
    if not w.end and not fumble:
        last = min(
            last, max((p.frame for p in w.ownership if p.track_id == runner), default=event.frame)
        )
    contacts = []
    for d in w.opponents(runner):
        i = pursuit(
            w, runner, d, event.frame, last, min(event.confidence, w.pair_q(runner, d)), True
        )
        if i is not None:
            contacts.append((i, d))
    stats = w.stats[runner]
    # A fixed post-transfer observation is usable even when the finish is off camera.
    if w.dx and w.direction_q >= w.cfg.min_confidence and event.frame in path:
        run = next(
            intervals((i for i in path if event.frame <= i <= last), w.clock, w.cfg, path), []
        )
        at = next(
            (i for i in run if w.clock[i] - w.clock[event.frame] >= w.cfg.advance_window_s), None
        )
        if at is not None:
            q0 = min(event.confidence, w.direction_q, path[event.frame].q, path[at].q)
            stats["initial_advance_yd"] = measure(
                w.depth(path[at]) - w.depth(path[event.frame]), q0, at, event.frame
            )
    if contacts:
        first, defender = min(contacts)
        stats["first_observed_contact_s"] = measure(
            w.clock[first] - w.clock[w.first],
            w.matchups[defender][runner]["possible_contact_s"].confidence,
            first,
            w.first,
            defender,
        )
    if (
        not w.end
        or fumble
        or w.end.track_id != runner
        or last not in path
        or not w.dx
        or w.direction_q < w.cfg.min_confidence
    ):
        w.notes.append("No reliable mapped carrier endpoint. Final yardage withheld.")
        return
    q = min(event.confidence, w.end.confidence, w.direction_q, path[last].q)
    gain = w.depth(path[last])
    stats["yards_gained_yd"] = measure(gain, q, last, event.frame)
    if baseline := stats.get("expected_gain_yd"):
        stats["yards_created_yd"] = measure(
            gain - float(baseline.value), min(q, baseline.confidence), last, event.frame
        )
    if contacts and w.end.kind == "tackle":
        q = min(q, stats["first_observed_contact_s"].confidence)
        stats["yards_after_contact_yd"] = measure(gain - w.depth(path[first]), q, last, first)
