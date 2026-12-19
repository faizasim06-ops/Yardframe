"""All comparisons use one camera shot and a single field coordinate system."""

from collections import defaultdict
from collections.abc import Iterable

from ..models import BallShot, FieldShot, Measurement, Media, PlayEvent, Segment, ShotTracks
from ..settings import MetricSettings
from .motion import Path, Point, Stats, intervals, measure

ENDS = {"tackle", "out_of_bounds", "end", "touchdown", "incompletion"}


class Window:
    def __init__(
        self,
        shot: Segment,
        media: Media,
        tracks: ShotTracks,
        field: FieldShot,
        ball: BallShot | None,
        cfg: MetricSettings,
    ):
        self.cfg = cfg
        self.events = (
            tuple(e for e in ball.events if e.confidence >= cfg.min_confidence) if ball else ()
        )
        self.ownership = ball.possession if ball else ()
        self.snap = self.event("snap")
        self.end = next((e for e in self.events if e.kind in ENDS), None)
        self.first = self.snap.frame if self.snap else shot.start_frame
        self.stop = self.end.frame + 1 if self.end else shot.end_frame
        self.clock = {i: media.seconds_at(i) for i in range(self.first, self.stop)}
        self.form = field.formation
        self.offense = self.form.offense if self.form else None
        self.dx = self.form.direction_x if self.form else None
        self.direction_q = (
            min(self.form.line_confidence, self.form.direction_confidence or 0.0)
            if self.form
            else 0.0
        )
        self.tracks = {t.id: t for t in tracks.tracks if t.kind == "player"}
        self.paths: dict[str, Path] = {}
        self.raw: dict[str, Path] = {}
        self.teams = {}
        for tid, tr in self.tracks.items():
            if tr.team and (tr.team_confidence or 0.0) >= max(
                cfg.min_team_confidence, cfg.min_confidence
            ):
                self.teams[tid] = tr.team
            path: Path = {}
            for p in tr.positions:
                pos = p.field_yd if field.reference == "absolute" else p.local_yd
                if p.frame in self.clock and pos and p.mapping_confidence:
                    path[p.frame] = Point(*pos, min(p.mapping_confidence, p.confidence))
            self.raw[tid] = path
            self.paths[tid] = {i: p for i, p in path.items() if p.q >= cfg.min_confidence}
        self.summary: Stats = {}
        self.stats: dict[str, Stats] = defaultdict(dict)
        self.matchups: dict[str, dict[str, Stats]] = defaultdict(lambda: defaultdict(dict))
        self.space: list[Measurement] = []
        self.notes: list[str] = []

    def event(self, kind: str) -> PlayEvent | None:
        return next((e for e in self.events if e.kind == kind), None)

    def depth(self, p: Point) -> float:
        assert self.dx and self.form
        return (p.x - self.form.scrimmage_x_yd) * self.dx

    def opponents(self, tid: str) -> list[str]:
        return [k for k, v in self.teams.items() if tid in self.teams and v != self.teams[tid]]

    def pair_q(self, a: str, b: str) -> float:
        return min(self.tracks[a].team_confidence or 0.0, self.tracks[b].team_confidence or 0.0)

    def nearest(self, tid: str, i: int, score: float) -> Measurement | None:
        """Avoid overstating space by silently skipping a closer but uncertain defender."""
        p = self.paths.get(tid, {}).get(i)
        if not p or tid not in self.teams:
            return None
        pool = [
            (p.distance(path[i]), k)
            for k, path in self.raw.items()
            if i in path
            and k != tid
            and self.tracks[k].team
            and self.tracks[k].team != self.teams[tid]
        ]
        if not pool:
            return None
        distance, opp = min(pool)
        q = min(score, p.q, self.raw[opp][i].q, self.pair_q(tid, opp))
        if q < self.cfg.min_confidence or opp not in self.teams:
            return None
        # A lost nearby defender must not create a sudden opening. Use adjacent
        # observations only to veto a reading, never to supply the distance itself.
        for k in self.opponents(tid):
            path = self.raw[k]
            if i in path:
                continue
            for sign in (-1, 1):
                j = i + sign
                while j in self.clock and abs(self.clock[j] - self.clock[i]) <= self.cfg.sustain_s:
                    if j in path:
                        if path[j].distance(p) < distance:
                            return None
                        break
                    j += sign
        return measure(distance, q, i, peer=opp)

    def sustained(self, frames: Iterable[int]) -> int | None:
        return next(
            (
                run[0]
                for run in intervals(frames, self.clock, self.cfg)
                if self.clock[run[-1]] - self.clock[run[0]] >= self.cfg.sustain_s - 1e-8
            ),
            None,
        )
