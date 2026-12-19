"""Clip-wide positioning for the pre-snap call, verdict and QB orientation."""

from collections import defaultdict
from collections.abc import Callable
from itertools import pairwise

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw

from ..field.geometry import project
from ..frames import ImageArray, oriented
from ..models import (
    Analysis,
    BallShot,
    Box,
    FieldShot,
    Forecast,
    Look,
    Media,
    ReadAnalysis,
    ReadShot,
    Segment,
    ShotTracks,
    Tracking,
)
from ..reads.vision import delta
from ..settings import DebugTheme, ReadSettings, ReadTheme
from .debug import _plane
from .lettering import title, type_line
from .markers import Stamp, Tile, _fade, _intersects, _label


def panel(call: Forecast, style: ReadTheme, debug: DebugTheme, scale: float, fmt: str) -> Tile:
    # The narrow nameplate, diagonal seam and field hashes share a baseline.
    image = Image.new("RGBA", (720, 324))
    draw = ImageDraw.Draw(image)
    ink, paper, accent = debug.panel, debug.primary, style.call_color
    draw.polygon([(0, 0), (345, 0), (335, 56), (0, 56)], fill=ink)
    type_line(image, "PRE-SNAP READ", 24, 28, 36, paper, 254, 790, 0.90)
    for x in (286, 302, 318):
        draw.polygon([(x, 12), (x + 9, 12), (x + 4, 44), (x - 5, 44)], fill=accent)
    draw.rectangle((0, 56, 719, 179), fill=paper)
    end = title(draw, (call.play or "").upper(), 28, 76, 84, ink, paper)
    seam = round(end) + 48
    draw.polygon([(seam, 56), (719, 56), (719, 179), (seam - 21, 179)], fill=accent)
    if call.side:
        type_line(
            image, call.side.upper() + " SIDE", seam + 18, 118, 54, ink, 720 - seam - 46, 880, 0.87
        )
    else:
        type_line(image, "SIDE UNCLEAR", seam + 18, 118, 42, ink, 720 - seam - 46, 760, 0.85)
    draw.rectangle((0, 180, 719, 323), fill=ink)
    for i, cue in enumerate(call.cues[:2]):
        y = 221 + 62 * i
        supports = (cue.contribution > 0) == (call.play == "pass")
        draw.rectangle((28, y - 3, 54, y + 3), fill=accent)
        if supports:
            draw.rectangle((38, y - 13, 44, y + 13), fill=accent)
        type_line(image, cue.reason, 78, y, style.label_size * 2, paper, 615, 600, 0.93)
    size = (
        max(2, 2 * round(style.panel_width * scale / 2)),
        max(2, 2 * round(style.panel_height * scale / 2)),
    )
    return Tile.make(image.resize(size, Image.Resampling.LANCZOS), fmt)


def interpolate(rows: tuple[Look, ...], media: Media, cfg: ReadSettings) -> dict[int, Look]:
    result = {s.frame: s for s in rows}
    clock = media.seconds_at
    for a, b in pairwise(rows):
        dt = clock(b.frame) - clock(a.frame)
        turn = delta(b.bearing_deg, a.bearing_deg)
        if dt > cfg.max_pose_gap_s or abs(turn) > cfg.max_turn_deg:
            continue
        for i in range(a.frame + 1, b.frame):
            change: dict[str, int | float | None] = {
                "frame": i,
                "bearing_deg": a.bearing_deg + turn * (clock(i) - clock(a.frame)) / dt,
            }
            if a.target_id != b.target_id:
                change.update(target_id=None, read_index=None)
            result[i] = a.model_copy(update=change)
    return result


def read_anchor(
    analysis: Analysis,
    tracking: Tracking,
    reads: ReadAnalysis,
    media: Media,
    debug: DebugTheme,
    style: ReadTheme,
) -> Box | None:
    """Choose one position for the entire clip, before any map or field label is laid out."""
    w, h = (media.height, media.width) if media.rotation % 180 else (media.width, media.height)
    scale = min(w, h) / debug.reference
    pad = max(2, round(scale * debug.margin))
    width = 2 * round(scale * style.panel_width / 2)
    height = 2 * round(scale * style.panel_height / 2)
    extra = round(scale * style.label_size * 2) if style.read_counter else 0
    # Leave the outer ribbon free for the network bug, timeline and status.
    gap = 3 * pad
    slots = []
    for y in (gap, h - gap - height - extra):
        for x in (pad, w - pad - width):
            if y >= pad and y + height + extra <= h - pad and x >= pad:
                slots.append((x, y, x + width, y + height + extra))
    obstacles: list[Box] = []
    graphics: list[Box] = []
    for s, t, study in zip(analysis.segments, tracking.shots, reads.shots, strict=True):
        if not (study.forecast or study.looks):
            continue
        graphics.extend(s.graphics_px)
        first = study.forecast.frozen_frame if study.forecast else study.looks[0].frame
        limit = media.seconds_at(first) + style.hold_seconds + style.result_seconds + 1
        obstacles.extend(
            p.box_px
            for tr in t.tracks
            for p in tr.positions
            if p.frame >= first and media.seconds_at(p.frame) < limit
        )

    def score(box: Box) -> tuple[int, float]:
        area = sum(
            max(0, min(box[2], g[2]) - max(box[0], g[0]))
            * max(0, min(box[3], g[3]) - max(box[1], g[1]))
            for g in obstacles
            if _intersects(box, g)
        )
        return (sum(_intersects(box, g) for g in graphics), area)

    return min(slots, key=score, default=None)


class ReadsLayer:
    def __init__(
        self,
        shot: Segment,
        tracks: ShotTracks,
        field: FieldShot,
        media: Media,
        debug: DebugTheme,
        fmt: str,
        size: tuple[int, int],
        bounds: dict[int, list[Box]],
        bodies: dict[int, list[Box]],
        study: ReadShot,
        cfg: ReadSettings,
        style: ReadTheme,
        play: BallShot,
        blend: Callable[[ImageArray, list[ImageArray], str, float], None],
        anchor: Box | None = None,
    ):
        self.bounds, self.bodies, self.graphics = bounds, bodies, shot.graphics_px
        self.blend = blend
        self.rotation = media.rotation
        self.style = style
        self.tags: dict[int, list[Stamp]] = defaultdict(list)
        self.cones: dict[int, list[tuple[int, int]]] = {}
        self.targets: dict[int, Box] = {}
        self.fade: dict[int, float] = {}
        w, h = size
        scale = min(size) / debug.reference
        margin = round(debug.margin * scale)
        self.stroke = max(1, round(2 * scale))
        clock = media.seconds_at

        if anchor is None:
            anchor = (margin, margin, w - margin, h - margin)
        ax, ay = int(anchor[0]), int(anchor[1])
        secondary = ay + 2 * round(style.panel_height * scale / 2) + round(6 * scale)

        def place(tiles: dict[int, Tile], counter: bool = False) -> None:
            # Fade on visibility changes only. Text swaps within the same slot
            # (a verdict, a new read number) keep the existing panel bright.
            x, y = (
                ax,
                secondary
                if counter and style.pre_snap and study.forecast and study.forecast.play
                else ay,
            )
            visible = {}
            for i, tile in sorted(tiles.items()):
                stamp = Stamp(tile, x, y, 1.0)
                box = stamp.bounds
                if box[2] > w or box[3] > h:
                    continue
                if any(_intersects(box, g) for g in (*self.graphics, *bounds[i])):
                    continue
                visible[i] = stamp
            unobstructed = _fade(
                [
                    i
                    for i, st in visible.items()
                    if not any(_intersects(st.bounds, p) for p in bodies[i])
                ],
                style.fade_frames,
            )
            for i, a in _fade(list(visible), style.fade_frames).items():
                stamp = visible[i]
                stamp.alpha = min(
                    a,
                    style.crossing_opacity
                    + (1 - style.crossing_opacity) * unobstructed.get(i, 0.0),
                )
                self.tags[i].append(stamp)
                bounds[i].append(stamp.bounds)

        call = study.forecast
        snap = next((e.frame for e in play.events if e.kind == "snap"), None)
        actual = study.observed
        text_size = max(10, round(style.label_size * scale))
        if style.pre_snap and call and call.play and snap is not None:
            hold_end = min(clock(snap) + style.hold_seconds, clock(shot.end_frame))
            if actual and actual.play_match is not None:
                # Reserve time for the verdict even on a short cut.
                hold_end = min(
                    hold_end, max(clock(actual.frame), clock(shot.end_frame) - style.result_seconds)
                )
            tile = panel(call, style, debug, scale, fmt)
            tiles = {
                i: tile for i in range(call.frozen_frame, shot.end_frame) if clock(i) < hold_end
            }
            if actual and actual.play_match is not None:
                status = ("✓ " if actual.play_match else "\u00d7 ") + call.play.title()
                status += " matched" if actual.play_match else " missed"
                if actual.side_match is not None:
                    status += "   ·   Side ✓" if actual.side_match else "   ·   Side \u00d7"
                verdict = _label(status, debug.primary, text_size, fmt, debug)
                until = max(hold_end, clock(actual.frame)) + style.result_seconds
                tiles.update(
                    {
                        i: verdict
                        for i in range(actual.frame, shot.end_frame)
                        if hold_end <= clock(i) < until
                    }
                )
            place(tiles)
        if not study.looks:
            if style.read_counter and (study.qb_window or snap is not None):
                stamp = _label("QB facing  ·  unavailable", style.cone_color, text_size, fmt, debug)
                first = snap if snap is not None else shot.start_frame
                place(
                    {
                        i: stamp
                        for i in range(first, shot.end_frame)
                        if clock(i) - clock(first) < style.hold_seconds
                    },
                    True,
                )
            return
        poses = interpolate(study.looks, media, cfg)
        qb_id = study.qb_window.track_id if study.qb_window else study.passer_id
        qb = {p.frame: p for tr in tracks.tracks if tr.id == qb_id for p in tr.positions}
        targets = {
            (tr.id, p.frame): p.box_px
            for tr in tracks.tracks
            for p in tr.positions
            if p.frame in poses
        }
        captions: dict[int, Tile] = {}
        if style.read_counter and study.qb_window:
            # Keep the same caption slot across interruptions, but never freeze
            # a direction, a receiver or a projected cone through missing evidence.
            gap = _label("QB facing  ·  unclear", style.cone_color, text_size, fmt, debug)
            captions.update(
                {
                    i: gap
                    for i in range(shot.start_frame, shot.end_frame)
                    if study.qb_window.start_s <= clock(i) <= study.qb_window.end_s
                }
            )
        zones = {i: r.zone for r in study.facing for i in range(r.first, r.last + 1)}
        for f in field.frames:
            i = f.frame
            if i not in poses or i not in qb or not f.yard_to_pixel:
                continue
            origin = qb[i].field_yd or qb[i].local_yd
            if not origin:
                continue
            look = poses[i]
            if style.read_counter:
                caption = "QB orientation  ·  " + (
                    "shoulders" if look.head_deg is None else "estimate"
                )
                if look.read_index and study.read_count:
                    caption = f"Read {look.read_index} of {int(study.read_count.value)}  ·  est."
                elif i in zones:
                    caption = f"QB facing  ·  {zones[i].upper()}  ·  est."
                captions[i] = _label(caption, style.cone_color, text_size, fmt, debug)
            if style.read_target and look.target_id and (look.target_id, i) in targets:
                self.targets[i] = targets[look.target_id, i]
            if not style.vision_cone:
                continue
            angles = np.radians(
                np.linspace(-cfg.cone_half_deg, cfg.cone_half_deg, 16) + look.bearing_deg
            )
            arc = np.array([np.cos(angles), np.sin(angles)]).T * cfg.cone_length_yd + origin
            shape = np.vstack((origin, arc))
            matrix = np.asarray(f.yard_to_pixel)
            depth = shape @ matrix[2, :2] + matrix[2, 2]
            if min(depth * depth[0]) <= 1e-6:
                continue
            uv = project(matrix, shape)
            if np.isfinite(uv).all():
                self.cones[i] = np.rint(uv).clip(-1e5, 1e5).astype(int).tolist()
        self.fade = _fade(sorted(self.cones.keys() | self.targets.keys()), style.fade_frames)
        place(captions, True)

    def paint(self, frame: av.VideoFrame, i: int) -> None:
        if i not in self.tags and i not in self.fade:
            return
        planes = [oriented(_plane(frame, k), self.rotation) for k in range(3)]
        if i in self.fade:
            mask = np.zeros_like(planes[0], order="C")
            if i in self.cones:
                vertices = np.array(self.cones[i], dtype=np.int32)
                cv2.fillConvexPoly(
                    mask, vertices, round(255 * self.style.cone_opacity), cv2.LINE_AA
                )
                cv2.polylines(
                    mask,
                    [vertices],
                    True,
                    round(255 * self.style.cone_opacity * 2),
                    self.stroke,
                    cv2.LINE_AA,
                )
            if i in self.targets:
                x, y, r, b = self.targets[i]
                radius = max(4, round((b - y) * 0.30))
                cv2.ellipse(
                    mask,
                    (round((x + r) / 2), round(b)),
                    (radius, max(2, radius // 3)),
                    0,
                    0,
                    360,
                    245,
                    self.stroke * 2,
                    cv2.LINE_AA,
                )
            for a, c, d, e in (*self.graphics, *self.bounds[i], *self.bodies[i]):
                mask[max(0, int(c)) : round(e) + 1, max(0, int(a)) : round(d) + 1] = 0
            self.blend(mask, planes, self.style.cone_color, self.fade[i])
        for s in self.tags.get(i, []):
            s.tile.blend(planes, s.x, s.y, self.style.opacity * s.alpha)
