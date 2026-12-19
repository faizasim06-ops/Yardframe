"""Per-shot positions, timestamps, camera compensation and snap evidence."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from ..field.geometry import MID, Matrix, project
from ..models import FieldShot, Media, Position, Segment, ShotTracks
from ..settings import BallSettings
from .observe import Film, Hit, Predictions


@dataclass(frozen=True)
class Sample:
    i: int
    time: float
    hit: Hit
    xy: Matrix
    diameter: float
    open_air: bool
    link: int


class Scene:
    def __init__(
        self,
        shot: Segment,
        tracks: ShotTracks,
        field: FieldShot | None,
        media: Media,
        film: Film,
        predictions: Predictions,
        cfg: BallSettings,
    ):
        self.shot = shot
        self.media = media
        self.cfg = cfg
        self.field = field
        self.formation = field.formation if field else None
        self.team = self.formation.offense if self.formation else None
        self.times = {i: media.seconds_at(i) for i in range(shot.start_frame, shot.end_frame)}
        self.short = min(media.width, media.height)
        self.tracks = {t.id: t for t in tracks.tracks if t.kind == "player" and t.team}
        self.people: dict[int, dict[str, Position]] = defaultdict(dict)
        for tid, t in self.tracks.items():
            for p in t.positions:
                self.people[p.frame][tid] = p
        self.film = film
        self.hits: dict[int, list[Sample]] = defaultdict(list)
        self.camera: dict[int, Matrix] = {}
        self.inverse: dict[int, Matrix] = {}
        self.poses = (
            {
                f.frame: np.asarray(np.linalg.inv(f.yard_to_pixel), dtype=float)
                for f in field.frames
                if f.yard_to_pixel
            }
            if field
            else {}
        )
        self.links: dict[int, int] = {}
        cam = np.eye(3)
        link = 0
        for i, now in self.times.items():
            view = film.rows[i]
            if view.motion is None:
                cam = np.eye(3)
                link += 1
            else:
                cam = np.asarray(view.motion) @ cam
            self.links[i] = link
            self.camera[i] = cam
            inv = np.asarray(np.linalg.inv(cam), dtype=float)
            self.inverse[i] = inv
            neural = predictions.rows.get(i, ())
            heights = [p.box_px[3] - p.box_px[1] for p in self.people[i].values()]
            typical = np.median(heights) if heights else self.short * 0.15
            for hit in (*neural, *view.visual):
                if hit.diameter < typical * 0.042 or hit.diameter > typical * 0.29:
                    continue
                if hit.detector is None and any(
                    np.hypot(hit.x - n.x, hit.y - n.y) < n.diameter for n in neural
                ):
                    continue
                air = not any(
                    left <= hit.x <= r and top <= hit.y <= bottom
                    for p in self.people[i].values()
                    for left, top, r, bottom in (p.box_px,)
                )
                xy = project(inv, np.array([hit.x, hit.y]))
                diameter = hit.diameter * float(np.linalg.norm(inv[0, :2]))
                self.hits[i].append(Sample(i, now, hit, xy, diameter, air, link))

    def nearest(self, time: float) -> int:
        return min(self.times, key=lambda i: abs(self.times[i] - time))

    def yards(self, i: int, tid: str) -> tuple[float, float] | None:
        p = self.people[i].get(tid)
        return (p.field_yd or p.local_yd) if p else None

    def torso(
        self, i: int, x: float, y: float, team: str | None = None, exclude: str | None = None
    ) -> list[tuple[float, str]]:
        """Arm-reach distance from the upper torso, normalized by visible player height."""
        result = []
        for tid, p in self.people[i].items():
            if tid == exclude or (team and self.tracks[tid].team != team):
                continue
            left, top, right, bottom = p.box_px
            height = max(1.0, bottom - top)
            dx = (x - (left + right) * 0.5) / height
            dy = (y - (top + height * 0.35)) / height
            distance = float(np.hypot(dx, dy))
            result.append((distance, tid))
        return sorted(result)


def snap_frame(scene: Scene) -> tuple[int, float] | None:
    form = scene.formation
    if not form:
        return None
    cfg = scene.cfg
    front = set()
    for i in form.sample_frames:
        for tid in scene.people[i]:
            pt = scene.yards(i, tid)
            if pt and abs(pt[0] - form.scrimmage_x_yd) < cfg.line_band_yd and abs(pt[1] - MID) < 9:
                front.add(tid)
    if len(front) < cfg.min_surge_players:
        return None
    indices = list(scene.times)
    stamps = np.array(list(scene.times.values()))
    signal = []
    for i in indices:
        changes = scene.film.rows[i].changes
        values = [changes[t] for t in front if t in changes]
        signal.append(float(np.median(values)) if len(values) >= cfg.min_surge_players else 0.0)
    activity = np.asarray(signal)
    for k, i in enumerate(indices):
        if stamps[k] - stamps[0] < 0.16:
            continue
        begin = int(np.searchsorted(stamps, stamps[k] - 0.32))
        last = int(np.searchsorted(stamps, stamps[k] + cfg.surge_seconds))
        if last >= len(indices):
            break
        before = float(np.median(activity[begin:k]))
        future = float(np.median(activity[k : last + 1]))
        if (
            before > 0.10
            or activity[k] < max(0.055, before + 0.035)
            or future < max(0.085, before + 0.06)
        ):
            continue
        j = indices[last]
        speeds = []
        for tid in front:
            a, b = scene.yards(i, tid), scene.yards(j, tid)
            if a and b:
                speeds.append(np.hypot(a[0] - b[0], a[1] - b[1]) / (stamps[last] - stamps[k]))
        if len(speeds) >= cfg.min_surge_players and np.median(speeds) < cfg.surge_speed_yd_s * 0.55:
            continue
        if not speeds and future < 0.17:
            continue
        return i, round(min(0.81, 0.48 + 1.5 * (future - before) + 0.01 * len(speeds)), 3)
    return None
