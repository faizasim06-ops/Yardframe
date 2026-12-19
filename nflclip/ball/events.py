"""Conservative play hypotheses. A carrier estimate never creates a measured ball position."""

from collections import defaultdict
from itertools import pairwise
from typing import Literal

import numpy as np

from ..field.geometry import ROWS, WIDTH, project
from ..models import BallPosition, BallShot, PlayEvent, Position, Possession
from .observe import blocked
from .scene import Sample, Scene, snap_frame
from .trajectory import Arc, flights, observation


def ground_candidates(sc: Scene, snap: int) -> list[Sample]:
    """Collect detections near the line and hashes, excluding helmet locations."""
    form = sc.formation
    if not form or not sc.field or sc.field.view == "end_zone":
        return []
    pool = []
    for i, items in sc.hits.items():
        if i not in sc.poses or i > snap:
            continue
        for p in items:
            if p.hit.detector is None:
                continue
            # A grounded football cannot be in the crown of a standing player's box.
            if any(
                left <= p.hit.x <= right and top <= p.hit.y <= top + 0.35 * (bottom - top)
                for player in sc.people[i].values()
                for left, top, right, bottom in (player.box_px,)
            ):
                continue
            x, y = project(sc.poses[i], np.array([p.hit.x, p.hit.y]))
            # A set ball must lie between the hashes, allowing for calibration error.
            margin = sc.cfg.set_tolerance_yd
            if abs(x - form.scrimmage_x_yd) < margin and ROWS[0] - margin < y < ROWS[1] + margin:
                pool.append(p)
    return pool


def set_ball(sc: Scene, snap: int) -> tuple[int, list[Sample]]:
    """Only strong resting detections can refine the snap time."""
    pool = [p for p in ground_candidates(sc, snap) if (p.hit.detector or 0) >= sc.cfg.set_score]
    if len(pool) < 4:
        return snap, []
    center = np.median([p.xy for p in pool], axis=0)
    d = np.median([p.diameter for p in pool])
    chosen = {
        p.i: p for p in pool if np.linalg.norm(p.xy - center) < d * sc.cfg.set_cluster_diameters
    }
    if len(chosen) < 4 or sc.times[snap] - sc.times[max(chosen)] > sc.cfg.set_max_age_s:
        return snap, []
    last = max(chosen)
    # Only move the estimate when a new detection actually leaves the resting spot.
    for i in range(last + 1, min(snap + 2, sc.shot.end_frame)):
        moving = [
            p
            for p in sc.hits[i]
            if p.hit.detector and 0.6 * d < np.linalg.norm(p.xy - center) < 2.8 * d
        ]
        if moving:
            return max(last, i - 1), list(chosen.values())
    return snap, list(chosen.values())


def resting_cluster(sc: Scene, snap: int) -> list[Sample]:
    """Fallback for a small ball at a crouched lineman's feet. Never retime the play."""
    form = sc.formation
    if not sc.team or not form or not form.direction_x:
        return []
    groups: dict[tuple[int, str], dict[int, Sample]] = defaultdict(dict)
    for p in ground_candidates(sc, snap - 1):
        for tid, player in sc.people[p.i].items():
            if sc.tracks[tid].team != sc.team:
                continue
            left, top, right, bottom = player.box_px
            if not (
                left <= p.hit.x <= right
                and top + sc.cfg.set_foot_fraction * (bottom - top) <= p.hit.y <= bottom
            ):
                continue
            xy = sc.yards(p.i, tid)
            if (
                not xy
                or not 0 <= form.direction_x * (form.scrimmage_x_yd - xy[0]) <= sc.cfg.line_band_yd
            ):
                continue
            votes = groups[p.link, tid]
            if p.i not in votes or p.hit.score > votes[p.i].hit.score:
                votes[p.i] = p
    accepted = []
    for votes in groups.values():
        if len(votes) < sc.cfg.set_min_samples:
            continue
        center = np.median([v.xy for v in votes.values()], axis=0)
        radius = sc.cfg.set_cluster_diameters * np.median([v.diameter for v in votes.values()])
        cluster = sorted(
            (v for v in votes.values() if np.linalg.norm(v.xy - center) < radius), key=lambda v: v.i
        )
        if (
            len(cluster) >= sc.cfg.set_min_samples
            and cluster[-1].time - cluster[0].time >= sc.cfg.set_min_seconds
        ):
            accepted.append(cluster)
    return accepted[0] if len(accepted) == 1 else []


def endpoint(
    sc: Scene, arc: Arc, receive: bool, team: str | None, exclude: str | None = None
) -> tuple[int, str] | None:
    """Short extrapolation for association only. Require a real tracked torso within reach."""
    anchor = arc.end if receive else arc.start
    # On a pitch, extrapolating back through a crossing teammate can switch the
    # thrower. Prefer two consistent, isolated observations within arm's reach.
    if not receive:
        contacts = []
        for sample in arc.anchors[:2]:
            nearby = sc.torso(sample.i, sample.hit.x, sample.hit.y, team, exclude)
            if not nearby or nearby[0][0] > sc.cfg.catch_reach:
                break
            if len(nearby) > 1 and nearby[1][0] - nearby[0][0] <= sc.cfg.launch_lead:
                break
            contacts.append(nearby[0][1])
        if len(contacts) == 2 and contacts[0] == contacts[1]:
            return anchor, contacts[0]
    options = []
    for shift in np.arange(-0.06, 0.17, 0.02):
        i = sc.nearest(sc.times[anchor] + float(shift if receive else -shift))
        if abs(sc.times[i] - sc.times[anchor]) > 0.16:
            continue
        x, y = arc.pixel(sc, i)
        for dist, tid in sc.torso(i, x, y, team, exclude)[:2]:
            if dist > sc.cfg.catch_reach:
                continue
            if receive:
                future = sum(tid in sc.people[j] for j in range(i, min(sc.shot.end_frame, i + 8)))
                if future < 3:
                    continue
            cost = dist + abs(sc.times[anchor] - sc.times[i]) * 1.15
            options.append((cost, i, tid))
    if not options:
        return None
    _, index, player = min(options)
    return index, player


def exchange(sc: Scene, snap: int) -> tuple[str, str, int] | None:
    """Backfield mesh with a backward-moving passer and a back advancing through the mesh."""
    f = sc.formation
    if not f or not f.direction_x or not sc.team:
        return None
    dx = f.direction_x
    start = sc.times[snap]
    before = sc.nearest(start + 0.35)
    pairs = []
    for back, tr in sc.tracks.items():
        a = sc.yards(before, back)
        if tr.team != sc.team or not a or dx * (a[0] - f.scrimmage_x_yd) > -4.8:
            continue
        for other, t in sc.tracks.items():
            if t.team != sc.team or other == back:
                continue
            b = sc.yards(before, other)
            if not b or abs(b[1] - a[1]) > 3.5 or not -4.5 < dx * (b[0] - f.scrimmage_x_yd) < -0.8:
                continue
            for i, stamp in sc.times.items():
                if not 0.48 <= stamp - start <= 1.65:
                    continue
                u, v = sc.yards(i, back), sc.yards(i, other)
                if not u or not v:
                    continue
                gap = float(np.hypot(u[0] - v[0], u[1] - v[1]))
                if gap > sc.cfg.handoff_radius_yd or dx * (v[0] - b[0]) > -0.8:
                    continue
                j = sc.nearest(stamp + 0.35)
                s, r = sc.yards(j, back), sc.yards(j, other)
                if not s or not r or dx * (s[0] - r[0]) < 1 or dx * (s[0] - a[0]) < 2.1:
                    continue
                pairs.append((gap, other, back, i))
    return min(pairs)[1:] if pairs else None


def stop(
    sc: Scene, tid: str, begin: int
) -> tuple[int, Literal["tackle", "out_of_bounds", "touchdown", "end"], str] | None:
    """Test sustained contact and a player going down or disappearing into a stopped pile."""
    form = sc.formation
    contact = []
    down = []
    last = None
    supported = []
    for i, stamp in sc.times.items():
        if i < begin or stamp - sc.times[begin] > sc.cfg.max_play_seconds:
            continue
        p = sc.people[i].get(tid)
        if not p:
            if last is not None and stamp - sc.times[last] > 0.4:
                break
            continue
        last = i
        left, t, r, b = p.box_px
        h = max(1.0, b - t)
        pt = sc.yards(i, tid)
        if pt and sc.field and form:
            if min(pt[1], WIDTH - pt[1]) < 0.33:
                return i, "out_of_bounds", "Carrier foot reached the sideline."
            if sc.field.reference == "absolute" and form.direction_x:
                direction = form.direction_x
                goal = 110 if direction == 1 else 10
                if (pt[0] - goal) * direction > 0.65 and p.confidence > 0.4:
                    supported.append(i)
                    if len(supported) >= 4:
                        return (
                            supported[0],
                            "touchdown",
                            "Carrier crossed the projected goal line. Scoring unconfirmed.",
                        )
        for oid, q in sc.people[i].items():
            if sc.tracks[oid].team == sc.tracks[tid].team:
                continue
            x, y, u, v = q.box_px
            dist = np.hypot((left + r - x - u) * 0.5, (t + b - y - v) * 0.5)
            if dist < max(h, v - y) * 0.74:
                contact.append(i)
                break
        if (r - left) / h > 1.18 and contact and stamp - sc.times[contact[-1]] < 0.35:
            down.append(i)
        recent = [k for k in down if stamp - sc.times[k] < 0.23]
        if len(recent) >= 3 and stamp - sc.times[recent[0]] >= 0.06 and len(contact) >= 4:
            return (
                recent[0],
                "tackle",
                "Sustained defensive contact followed by a horizontal carrier.",
            )
    if last and contact and sc.times[last] - sc.times[contact[-1]] < 0.25:
        near = [j for j in contact if sc.times[last] - sc.times[j] < 0.72]
        if len(near) >= 4 and sc.times[near[-1]] - sc.times[near[0]] >= sc.cfg.min_contact_seconds:
            # Require nearby downed players. Loss of the ID alone cannot end the play.
            center = sc.people[last][tid]
            for k, stamp in sc.times.items():
                if not 0 <= stamp - sc.times[last] <= 0.72:
                    continue
                for p in sc.people[k].values():
                    left, t, r, b = p.box_px
                    if (r - left) > 1.15 * (b - t) and np.linalg.norm(
                        np.subtract(p.foot_px, center.foot_px)
                    ) < 1.5 * (center.box_px[3] - center.box_px[1]):
                        return k, "end", "Carrier lost in contact with nearby players down."
    return None


def rebound(sc: Scene, arc: Arc) -> list[Sample]:
    """Require a descending, unclaimed ball at foot level followed by a visible bounce."""
    impact = arc.anchors[-1]
    i = impact.i
    d = arc.scale
    if not impact.open_air or (impact.hit.detector or 0) < 0.35:
        return []
    if impact.xy[1] - arc.anchors[-4].xy[1] < 1.25 * d:
        return []
    if not any(
        abs(p.foot_px[1] - impact.hit.y) < 1.8 * impact.hit.diameter
        and abs(p.foot_px[0] - impact.hit.x) < 10 * impact.hit.diameter
        for p in sc.people[i].values()
    ):
        return []
    path = [impact]
    for k in range(i + 1, sc.shot.end_frame):
        dt = sc.times[k] - path[-1].time
        if dt > sc.cfg.gap_seconds or sc.times[k] - impact.time > 0.23:
            break
        targets = [
            p
            for p in sc.hits[k]
            if p.link == impact.link
            and p.open_air
            and (p.hit.detector or 0) >= 0.35
            and 0.55 * d < p.diameter < 1.8 * d
            and p.xy[1] < path[-1].xy[1]
            and np.linalg.norm(p.xy - path[-1].xy) < d * dt * 62
        ]
        if targets:
            path.append(min(targets, key=lambda p: float(np.linalg.norm(p.xy - path[-1].xy))))
        if len(path) >= 3 and impact.xy[1] - path[-1].xy[1] > d:
            return path[1:]
    return []


def held_gap(sc: Scene, tid: str, a: Sample, b: Sample) -> list[BallPosition]:
    """Fit only between two detections on the same continuously tracked carrier."""
    dt = b.time - a.time
    if b.i <= a.i + 1 or a.link != b.link or not 0 < dt <= sc.cfg.gap_seconds:
        return []

    def torso_box(p: Position) -> tuple[float, float, float]:
        left, top, right, bottom = p.box_px
        return (left + right) / 2, top, max(1.0, bottom - top)

    def offset(s: Sample) -> tuple[float, float]:
        x, y, h = torso_box(sc.people[s.i][tid])
        return (s.hit.x - x) / h, (s.hit.y - y) / h

    ax, ay = offset(a)
    bx, by = offset(b)
    if np.hypot(bx - ax, by - ay) > sc.cfg.held_max_shift:
        return []
    fitted = []
    for i in range(a.i + 1, b.i):
        player = sc.people[i].get(tid)
        if not player:
            return []
        u = (sc.times[i] - a.time) / dt
        cx, top, h = torso_box(player)
        x, y = cx + h * (ax + u * (bx - ax)), top + h * (ay + u * (by - ay))
        near = sc.torso(i, x, y)
        if (
            near[0][1] != tid
            or near[0][0] > sc.cfg.held_reach
            or (len(near) > 1 and near[1][0] <= sc.cfg.held_reach)
            or blocked(x, y, sc.shot.graphics_px)
        ):
            return []
        fitted.append(
            BallPosition(
                frame=i,
                center_px=(round(x, 2), round(y, 2)),
                diameter_px=round(a.hit.diameter + u * (b.hit.diameter - a.hit.diameter), 2),
                source="fit",
                phase="held",
                confidence=min(a.hit.score, b.hit.score, player.confidence, 0.5),
            )
        )
    return fitted


class Play:
    def __init__(self, sc: Scene, snap: int):
        self.sc = sc
        self.snap = snap
        self.events: list[PlayEvent] = []
        self.positions: dict[int, BallPosition] = {}
        self.possession: dict[int, Possession] = {}

    def event(
        self,
        kind: str,
        i: int,
        score: float,
        why: str,
        tid: str | None = None,
        other: str | None = None,
        inferred: bool = True,
    ) -> None:
        self.events.append(
            PlayEvent(
                kind=kind,
                frame=i,
                seconds=round(self.sc.times[i], 5),
                since_snap=round(self.sc.times[i] - self.sc.times[self.snap], 5),
                confidence=round(score, 3),
                evidence=why,
                inferred=inferred,
                track_id=tid,
                other_track_id=other,
            )
        )

    def hold(self, tid: str, first: int, last: int, score: float) -> None:
        sc = self.sc
        likely: dict[int, Sample] = {}
        for i in range(first, last + 1):
            if tid not in sc.people[i]:
                continue
            for p in sc.hits[i]:
                if (p.hit.detector or 0) < (
                    0.5 if self.events[-1].kind in {"tackle", "end", "catch"} else 0.26
                ):
                    continue
                dist, who = sc.torso(i, p.hit.x, p.hit.y)[0]
                if who == tid and dist < sc.cfg.held_reach:
                    likely[i] = p
                    break
        previous = None
        for i in range(first, last + 1):
            if tid not in sc.people[i]:
                continue
            hit = likely.get(i)
            seen = hit is not None and any(
                0 < abs(sc.times[k] - sc.times[i]) < 0.105
                and hit.link == neighbor.link
                and np.linalg.norm(hit.xy - neighbor.xy) < 2.6 * hit.diameter
                for k, neighbor in likely.items()
            )
            if seen and hit and i not in self.positions:
                if previous and not any(j in self.positions for j in range(previous.i + 1, i)):
                    for fitted in held_gap(sc, tid, previous, hit):
                        self.positions[fitted.frame] = fitted
                self.positions[i] = observation(hit, "held", 0.72)
                previous = hit
            q = sc.people[i][tid]
            confidence = min(0.8 if seen else 0.56, score, 0.32 + 0.54 * q.confidence)
            self.possession[i] = Possession(
                frame=i,
                track_id=tid,
                team=sc.tracks[tid].team,
                source="proximity" if seen else "inferred",
                confidence=round(confidence, 3),
            )

    def loose(self, tid: str, first: int, last: int, arcs: list[Arc]) -> bool:
        """After established possession, require a second arc from contact to a bounce."""
        sc = self.sc
        for arc in arcs:
            if (
                arc.end > last
                or sc.times[arc.start] - sc.times[first] < 0.35
                or arc.confidence < 0.82
            ):
                continue
            ball = arc.anchors[0].hit
            near = sc.torso(arc.start, ball.x, ball.y)
            if not near or near[0][1] != tid or near[0][0] > 0.38 or (ball.detector or 0) < 0.35:
                continue
            if not any(
                dist < 0.78 and sc.tracks[other].team != sc.tracks[tid].team for dist, other in near
            ):
                continue
            bounce = rebound(sc, arc)
            if not bounce:
                continue
            self.event(
                "fumble",
                arc.start,
                0.48,
                "Ball left carrier in contact and bounced near feet.",
                tid,
            )
            self.hold(tid, first, arc.start - 1, 0.55)
            for pos in arc.points(sc, "loose"):
                self.positions[pos.frame] = pos
            for p in bounce:
                self.positions[p.i] = observation(p, "loose", 0.62)
            # Require repeated, unambiguous proximity after the bounce before assigning control.
            prev = bounce[-1]
            run: list[tuple[int, str]] = []
            for i in range(prev.i + 1, sc.shot.end_frame):
                dt = sc.times[i] - prev.time
                if dt > sc.cfg.gap_seconds or sc.times[i] - bounce[-1].time > 0.7:
                    break
                candidates = [
                    p
                    for p in sc.hits[i]
                    if p.link == prev.link
                    and (p.hit.detector or 0) > 0.45
                    and np.linalg.norm(p.xy - prev.xy) < dt * arc.scale * 48
                ]
                if len(candidates) != 1:
                    continue
                prev = candidates[0]
                nearby = sc.torso(i, prev.hit.x, prev.hit.y)
                if not nearby or nearby[0][0] > 0.33 or (len(nearby) > 1 and nearby[1][0] < 0.5):
                    run.clear()
                    continue
                player = nearby[0][1]
                if run and run[-1][1] != player:
                    run.clear()
                run.append((i, player))
                start = run[0][0]
                if len(run) >= 3 and sc.times[i] - sc.times[start] >= 0.12:
                    self.event(
                        "recovery",
                        start,
                        0.5,
                        "Repeated isolated ball proximity after bounce.",
                        player,
                        tid,
                    )
                    self.hold(player, start, i, 0.5)
                    break
            return True
        return False

    def finish(self, tid: str, first: int, score: float, arcs: list[Arc]) -> None:
        result = stop(self.sc, tid, first)
        last = (
            result[0]
            if result
            else self.sc.nearest(self.sc.times[first] + self.sc.cfg.carry_limit_seconds)
        )
        if self.loose(tid, first, last, arcs):
            return
        if result:
            self.event(
                result[1], last, min(score, 0.54 if result[1] == "end" else 0.63), result[2], tid
            )
        self.hold(tid, first, last, score)


def analyze_play(sc: Scene) -> BallShot:
    segment = sc.shot.index
    candidate = snap_frame(sc)
    if not candidate:
        return BallShot(
            segment=segment, status="unavailable", reason="No supported opening alignment and snap."
        )
    raw, score = candidate
    snap, stationary = set_ball(sc, raw)
    play = Play(sc, snap)
    # Bracket missed set-ball frames in stabilized space to avoid a flashing fast-mode marker.
    ordered = sorted(stationary, key=lambda s: s.i) if stationary else resting_cluster(sc, snap)
    for before, after in pairwise(ordered):
        if (
            after.time - before.time > sc.cfg.gap_seconds
            or before.link != after.link
            or after.i >= snap
        ):
            continue
        for j in range(before.i + 1, after.i):
            weight = (sc.times[j] - before.time) / (after.time - before.time)
            x, y = project(sc.camera[j], before.xy + (after.xy - before.xy) * weight)
            play.positions[j] = BallPosition(
                frame=j,
                center_px=(round(x, 2), round(y, 2)),
                diameter_px=(before.hit.diameter + after.hit.diameter) / 2,
                source="fit",
                phase="set",
                confidence=0.55 if stationary else sc.cfg.set_score,
            )
    for resting in ordered:
        if resting.i < snap:
            play.positions[resting.i] = observation(resting, "set", 0.87 if stationary else 0.45)
    play.event(
        "snap",
        snap,
        max(score, 0.85 if stationary else 0.0),
        "Set football and coordinated line movement."
        if stationary
        else "Coordinated movement near the line.",
        inferred=not bool(stationary),
    )
    arcs = flights(sc, max(sc.shot.start_frame, snap - 3))
    owner = None
    begin = sc.nearest(sc.times[snap] + 0.15)
    for arc in arcs:
        delay = sc.times[arc.start] - sc.times[snap]
        if (
            sum((s.hit.detector or 0) >= sc.cfg.anchor_score for s in arc.anchors)
            < sc.cfg.min_detector_support
        ):
            continue
        if arc.confidence < sc.cfg.min_arc_score or delay < 0 or delay > sc.cfg.max_play_seconds:
            continue
        if delay <= 0.32 and not owner:
            target = endpoint(sc, arc, True, sc.team)
            if target:
                begin, owner = target
                for p in arc.points(sc, "snap"):
                    play.positions[p.frame] = p
            continue
        if delay < 0.39:
            continue
        source = endpoint(sc, arc, False, sc.team)
        if not source:
            continue
        _, thrower = source
        team = sc.tracks[thrower].team
        target = endpoint(sc, arc, True, team, thrower)
        if not target and arc.confidence < 0.86:
            continue
        release = arc.start
        # A backward toss is already in open flight beside the passer.
        direction = sc.formation.direction_x if sc.formation else None
        axis = 1 if sc.field and sc.field.view == "end_zone" else 0
        displacement = (arc.anchors[-1].xy - arc.anchors[0].xy)[axis] * (-1 if axis else 1)
        pitch = direction and direction * displacement < -4 * arc.scale
        for sample in [] if pitch else arc.anchors[:6]:
            if sample.time - sc.times[arc.start] > 0.17:
                break
            dist = dict((tid, d) for d, tid in sc.torso(sample.i, sample.hit.x, sample.hit.y)).get(
                thrower, 1.0
            )
            if dist > 0.42:
                break
            release = sample.i
        if not direction and target and sc.formation:
            a = sc.yards(release, thrower)
            b = sc.yards(release, target[1])
            line = sc.formation.scrimmage_x_yd
            pitch = bool(a and b and abs(b[0] - line) > abs(a[0] - line) + 2)
        play.event(
            "pitch" if pitch else "release",
            release,
            arc.confidence,
            "Ball separates from the thrower into a camera-compensated arc.",
            thrower,
            inferred=True,
        )
        if owner and owner != thrower:
            # A track break does not prove a transfer. Leave the middle unassigned.
            play.hold(owner, begin, min(release - 1, sc.nearest(sc.times[begin] + 0.35)), 0.55)
            begin = max(
                sc.nearest(sc.times[release] - 0.25), max(play.possession, default=begin) + 1
            )
        play.hold(thrower, begin, release - 1, 0.73)
        for p in arc.points(sc, "flight"):
            if p.frame >= release:
                play.positions[p.frame] = p
        if target:
            caught, receiver = target
            caught = max(arc.end, caught)
            play.event(
                "catch",
                caught,
                min(0.75, arc.confidence),
                "Flight terminates within reach of a continuing teammate track. Control inferred.",
                receiver,
                thrower,
            )
            play.finish(receiver, caught, 0.73, arcs)
        elif not pitch and (bounce := rebound(sc, arc)):
            play.event(
                "incompletion", arc.end, 0.6, "Unclaimed pass descended to foot level and bounced."
            )
            for seen in bounce:
                play.positions[seen.i] = observation(seen, "loose", 0.62)
        break
    if len(play.events) == 1:
        swap = exchange(sc, snap)
        if swap and (not owner or swap[0] == owner):
            giver, back, i = swap
            play.hold(giver, begin, i - 1, 0.56)
            play.event(
                "handoff",
                i,
                0.51,
                "Backfield tracks meet and separate with the back advancing. Transfer inferred.",
                back,
                giver,
            )
            play.finish(back, i, 0.51, arcs)
        elif owner:
            play.hold(owner, begin, sc.nearest(sc.times[begin] + sc.cfg.possession_gap), 0.55)
    complete = any(
        e.kind in {"incompletion", "end", "tackle", "out_of_bounds", "touchdown"}
        for e in play.events
    )
    return BallShot(
        segment=segment,
        status="tracked" if complete else "partial",
        positions=tuple(play.positions[i] for i in sorted(play.positions)),
        possession=tuple(play.possession[i] for i in sorted(play.possession)),
        events=tuple(play.events),
        reason=None if complete else "End of play unconfirmed.",
    )
