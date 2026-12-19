"""Optional live measurements drawn only on mapped, supported observations."""

from collections import defaultdict
from math import cos, pi, sin

import numpy as np

from ..field.geometry import project
from ..models import BallShot, Box, FieldShot, Media, MetricShot, ShotTracks
from ..settings import DebugTheme, FieldTheme
from .markers import Stamp, _fade, _intersects, _label

Point = tuple[int, int]


class Live:
    def __init__(
        self,
        tracks: ShotTracks,
        field: FieldShot,
        play: BallShot | None,
        metrics: MetricShot | None,
        cfg: FieldTheme,
        debug: DebugTheme,
        media: Media,
        fmt: str,
        size: tuple[int, int],
        bounds: dict[int, list[Box]],
        bodies: dict[int, list[Box]],
        graphics: tuple[Box, ...],
        names: dict[str, str],
    ):
        self.pockets: dict[int, list[tuple[Point, Point]]] = {}
        self.gaps: dict[int, list[tuple[Point, Point]]] = {}
        self.labels: dict[int, list[Stamp]] = defaultdict(list)
        self.alpha: dict[int, float] = {}
        self.gain: dict[int, float] = {}
        if not play or not metrics:
            return
        w, h = size
        scale = min(size) / debug.reference
        px = max(10, round(cfg.live_label_size * scale))
        paths = {t.id: {p.frame: p for p in t.positions} for t in tracks.tracks}
        mapped = {
            p.frame: np.asarray(p.yard_to_pixel, dtype=np.float64)
            for p in field.frames
            if p.yard_to_pixel
        }
        players = {p.track_id: p for p in metrics.players}
        events = {e.kind: e for e in play.events}
        snap = events.get("snap")
        if not snap:
            return
        throw = events.get("release")
        catch = events.get("catch")
        pending: dict[str, dict[int, Stamp]] = defaultdict(dict)

        def label(key: str, i: int, caption: str, xy: tuple[float, float], ink: str) -> None:
            tile = _label(caption, ink, px, fmt, debug)
            x = round(xy[0]) - tile.w // 2
            y = round(xy[1]) - tile.h - px // 2
            stamp = Stamp(tile, x, y, 1.0)
            if not (0 <= x <= w - tile.w and 0 <= y <= h - tile.h):
                return
            if any(_intersects(stamp.bounds, g) for g in (*graphics, *bounds[i], *bodies[i])):
                return
            bounds[i].append(stamp.bounds)
            pending[key][i] = stamp

        clock = media.seconds_at
        if throw and throw.track_id:
            qb = paths.get(throw.track_id, {})
            pressure = metrics.summary.get("time_to_pressure_s")
            unit = np.asarray([(cos(i * pi / 18), sin(i * pi / 18)) for i in range(36)])
            for sample in metrics.pocket_space_yd:
                i = sample.frame
                if i not in qb or i not in mapped or not snap.frame <= i <= throw.frame:
                    continue
                p = qb[i]
                pt = p.field_yd or p.local_yd
                if not pt:
                    continue
                if cfg.pocket:
                    radius = min(cfg.pocket_max_yd, float(sample.value))
                    arc = project(mapped[i], unit * radius + pt)
                    if np.isfinite(arc).all() and np.max(np.abs(arc)) < 10 * max(w, h):
                        points = [(round(float(x)), round(float(y))) for x, y in arc]
                        self.pockets[i] = list(zip(points, points[1:] + points[:1], strict=True))
                if cfg.pressure_timer:
                    reached = pressure is not None and pressure.frame <= i
                    elapsed = (
                        float(pressure.value)
                        if reached and pressure
                        else clock(i) - clock(snap.frame)
                    )
                    prefix = "Pressure" if reached else "QB"
                    name = names.get(throw.track_id, "")
                    label(
                        "timer",
                        i,
                        f"{name} {prefix}  {elapsed:.1f} s".strip(),
                        (p.foot_px[0], p.box_px[1]),
                        cfg.pressure_color if reached else debug.primary,
                    )
        if cfg.separation and catch and catch.track_id in players and catch.track_id:
            receiver = players[catch.track_id]
            for phase in ("release", "catch"):
                gap = receiver.summary.get(f"separation_at_{phase}_yd")
                if not gap or not gap.peer_id:
                    continue
                for i, p in paths[catch.track_id].items():
                    if i not in mapped or abs(clock(i) - clock(gap.frame)) > cfg.gap_seconds / 2:
                        continue
                    opponent = paths.get(gap.peer_id, {}).get(i)
                    if not opponent:
                        continue
                    a, b = p.field_yd or p.local_yd, opponent.field_yd or opponent.local_yd
                    if (
                        not a
                        or not b
                        or min(p.mapping_confidence or 0, opponent.mapping_confidence or 0)
                        < cfg.live_min_confidence
                    ):
                        continue
                    x, y = p.foot_px
                    u, v = opponent.foot_px
                    self.gaps[i] = [((round(x), round(y)), (round(u), round(v)))]
                    distance = float(np.hypot(a[0] - b[0], a[1] - b[1]))
                    label("gap", i, f"{distance:.1f} yd", ((x + u) / 2, (y + v) / 2), cfg.gap_color)
        if cfg.key_players:
            for event in (events.get("handoff"), events.get("pitch"), catch, throw):
                if not event or not event.track_id or event.track_id not in players:
                    continue
                if event is throw and cfg.pressure_timer:
                    continue
                tid = event.track_id
                role = "QB" if event is throw else "REC" if event is catch else "BALL"
                tag = names.get(tid, role + " " + tid.split("-")[-1])
                for m in players[tid].motion:
                    i = m.frame
                    if (
                        i not in paths[tid]
                        or i not in mapped
                        or m.confidence < cfg.live_min_confidence
                    ):
                        continue
                    if event is throw:
                        if not snap.frame <= i <= event.frame:
                            continue
                    elif i < event.frame:
                        continue
                    p = paths[tid][i]
                    label(
                        tid,
                        i,
                        f"{tag}  {m.speed_mph:.0f} mph",
                        (p.foot_px[0], p.box_px[1]),
                        debug.primary,
                    )
        self.alpha = _fade(sorted(self.pockets), cfg.fade_frames)
        self.gain = _fade(sorted(self.gaps), cfg.fade_frames)
        for stamps in pending.values():
            for i, a0 in _fade(sorted(stamps), cfg.fade_frames).items():
                stamps[i].alpha = a0
                self.labels[i].append(stamps[i])
