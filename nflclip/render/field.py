"""Camera-aligned yard guides, estimated scrimmage stripe, status and optional map."""

from collections import defaultdict
from functools import lru_cache

import av
import cv2
import numpy as np
from PIL import ImageColor

from ..field.geometry import LENGTH, WIDTH, Matrix, project
from ..frames import ImageArray, oriented
from ..models import (
    BallPosition,
    BallShot,
    Box,
    FieldShot,
    GradeShot,
    Media,
    MetricShot,
    ReadShot,
    Segment,
    ShotTracks,
    Tackler,
)
from ..settings import CardTheme, DebugTheme, FieldTheme, MarkerTheme, ReadSettings, ReadTheme
from .card import place_card
from .debug import Tag, _plane
from .live import Live
from .markers import Stamp, _fade, _intersects, _label
from .minimap import ARROWS, Minimap
from .reads import ReadsLayer

Point = tuple[int, int]
Line = tuple[Point, Point]


@lru_cache(maxsize=16)
def _yuv(color: str) -> tuple[int, ...]:
    rgb = np.full((4, 4, 3), ImageColor.getrgb(color)[:3], dtype=np.uint8)
    image = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv444p")
    return tuple(int(_plane(image, k)[0, 0]) for k in range(3))


def _blend(mask: ImageArray, planes: list[ImageArray], ink: str, alpha: float) -> None:
    """Blend just the painted pixels. Subsample coverage at chroma resolution."""
    for plane, value in zip(planes, _yuv(ink), strict=True):
        if plane.shape != mask.shape:
            mask = np.asarray(
                cv2.resize(mask, plane.shape[::-1], interpolation=cv2.INTER_AREA), dtype=np.uint8
            )
        if plane is planes[0] or plane is planes[1]:
            pts = cv2.findNonZero(mask)
            if pts is None:
                return
            col, row = pts[:, 0].T
            a = mask[row, col].astype(np.float32) * (alpha / 255)
        plane[row, col] = np.rint(plane[row, col] * (1 - a) + value * a).astype(np.uint8)


def segments(h: Matrix, xs: list[float], size: tuple[int, int]) -> list[Line | None]:
    """Clip sideline-to-sideline segments to the actual frame, excluding the horizon."""
    w, height = size
    x, y = np.meshgrid(xs, [0.0, WIDTH])
    pts = np.stack((x, y), axis=-1)
    depth = pts @ h[2, :2] + h[2, 2]
    origin = np.linalg.solve(h, np.array([w * 0.5, height * 0.5, 1.0]))[2]
    valid = np.all(depth * origin > 1e-6, axis=0)
    uv = project(h, pts)
    out: list[Line | None] = []
    for i, ok in enumerate(valid):
        if not ok or not np.isfinite(uv[:, i]).all():
            out.append(None)
            continue
        a, b = np.rint(uv[:, i]).clip(-1e6, 1e6).astype(int).tolist()
        visible, start, end = cv2.clipLine((0, 0, w, height), a, b)
        out.append(((start[0], start[1]), (end[0], end[1])) if visible else None)
    return out


class FieldLayer:
    def __init__(
        self,
        shot: Segment,
        tracks: ShotTracks,
        field: FieldShot,
        media: Media,
        cfg: FieldTheme,
        debug: DebugTheme,
        markers: MarkerTheme,
        fmt: str,
        tag: Tag | None,
        carriers: dict[int, str] | None = None,
        accent: str = "#ffca6b",
        timeline: dict[int, Box] | None = None,
        positions: dict[int, BallPosition] | None = None,
        tackler: Tackler | None = None,
        reads: ReadShot | None = None,
        read_cfg: ReadSettings | None = None,
        read_theme: ReadTheme | None = None,
        play: BallShot | None = None,
        grades: GradeShot | None = None,
        card_theme: CardTheme | None = None,
        anchor: Box | None = None,
        metrics: MetricShot | None = None,
        roster: dict[str, str] | None = None,
        yards_to_go: float | None = None,
    ):
        self.cfg = cfg
        self.rotation = media.rotation
        self.fallback = tag
        self.bounds: dict[int, list[Box]] = defaultdict(list)
        self.guides: dict[int, list[Line]] = defaultdict(list)
        self.lines: dict[int, Line] = {}
        for index, rect in (timeline or {}).items():
            self.bounds[index].append(rect)
        self.labels: dict[int, list[Stamp]] = defaultdict(list)
        self.outline = debug.panel
        self.bodies: dict[int, list[Box]] = defaultdict(list)
        self.graphics = shot.graphics_px
        for t in tracks.tracks:
            for p in t.positions:
                self.bodies[p.frame].append(p.box_px)
        self.size = (
            (media.height, media.width) if self.rotation % 180 else (media.width, media.height)
        )
        dw, dh = self.size
        aspect = float(media.sample_aspect_ratio)
        if self.rotation % 180:
            aspect = 1 / aspect
        scale = min(self.size) / debug.reference
        self.stroke = max(1, round(cfg.line_width * scale))
        absolute = field.reference == "absolute"
        state = "Field mapped" if absolute else "Local yards"
        self.mapped = Tag.make(shot, media, debug, fmt, tracks, state) if tag else None
        active = [f.frame for f in field.frames if f.yard_to_pixel is not None]
        self.alpha = _fade(active, cfg.fade_frames)
        self.screen = _fade(
            [f.frame for f in field.frames if f.yard_to_pixel is None], cfg.fade_frames
        )
        # Only a ball resting on the field is a valid ground-plane observation.
        resting = {}
        for frame in field.frames:
            sample = (positions or {}).get(frame.frame)
            if sample and sample.phase == "set" and frame.yard_to_pixel:
                x, y = project(
                    np.asarray(np.linalg.inv(frame.yard_to_pixel), dtype=np.float64),
                    np.asarray(sample.center_px),
                )
                resting[frame.frame] = (float(x), float(y))
                u, v = sample.center_px
                radius = sample.diameter_px
                self.bodies[frame.frame].append((u - radius, v - radius, u + radius, v + radius))
        reserve = [anchor] if anchor and reads and (reads.forecast or reads.looks) else []
        self.map = (
            Minimap(
                shot,
                field,
                tracks,
                cfg,
                debug,
                markers,
                fmt,
                self.size,
                aspect,
                {i: [*self.bodies[i], *self.bounds[i], *reserve] for i in active},
                active,
                media,
                carriers,
                accent,
                resting,
                tackler,
            )
            if cfg.minimap
            else None
        )
        self.status = _fade(
            [i for i in active if not self.map or i not in self.map.alpha], cfg.fade_frames
        )
        if tag:
            for i in self.screen:
                self.bounds[i].append(tag.bounds)
        if self.mapped:
            for i in self.status:
                self.bounds[i].append(self.mapped.bounds)
        if self.map and self.map.bounds:
            for i in self.map.alpha:
                self.bounds[i].append(self.map.bounds)
        self.read_layer = (
            ReadsLayer(
                shot,
                tracks,
                field,
                media,
                debug,
                fmt,
                self.size,
                self.bounds,
                self.bodies,
                reads,
                read_cfg,
                read_theme,
                play,
                _blend,
                anchor,
            )
            if reads and read_cfg and read_theme and play
            else None
        )
        self.cards = (
            place_card(
                shot,
                media,
                play,
                grades,
                card_theme,
                debug,
                fmt,
                self.size,
                self.bounds,
                self.bodies,
            )
            if play and grades and card_theme
            else {}
        )
        self.live = Live(
            tracks,
            field,
            play,
            metrics,
            cfg,
            debug,
            media,
            fmt,
            self.size,
            self.bounds,
            self.bodies,
            self.graphics,
            roster or {},
        )
        self.first_down: dict[int, Line] = {}
        formation = field.formation
        if (
            formation
            and formation.direction_x
            and cfg.first_down
            and yards_to_go is not None
            and 0 < yards_to_go <= 100
        ):
            target = formation.scrimmage_x_yd + formation.direction_x * yards_to_go
            if not absolute or 10 <= target <= 110:
                for pose in field.frames:
                    if pose.yard_to_pixel:
                        mark = segments(np.array(pose.yard_to_pixel), [target], self.size)[0]
                        if mark:
                            self.first_down[pose.frame] = mark
        los = formation.scrimmage_x_yd if formation and cfg.scrimmage else None
        arrow = (
            ARROWS[formation.direction]
            if formation and cfg.direction and formation.direction
            else ""
        )
        caption = "Est. LOS" if los is not None else ""
        if arrow:
            caption += ("  " if caption else "Play  ") + arrow
        chip = (
            _label(
                caption, cfg.scrimmage_color, max(10, round(markers.label_size * scale)), fmt, debug
            )
            if caption
            else None
        )
        numbers = range(10, 111, 5) if absolute else range(-int(LENGTH), int(LENGTH) + 1, 5)
        xs = (
            [float(x) for x in numbers if los is None or abs(los - x) > 0.55]
            if cfg.yard_lines
            else []
        )
        yard_tags = []
        if absolute:
            for number in xs:
                value = int(min(number - 10, 110 - number))
                yard_tags.append(
                    _label(
                        str(value) if value else "G",
                        cfg.guide_color,
                        max(9, round(cfg.guide_label_size * scale)),
                        fmt,
                        debug,
                    )
                )
        if formation and chip:
            xs.append(formation.scrimmage_x_yd)
        if not xs:
            return
        pending: dict[int, dict[int, Stamp]] = defaultdict(dict)
        for pose in field.frames:
            if not pose.yard_to_pixel:
                continue
            i = pose.frame
            stripes = segments(np.array(pose.yard_to_pixel), xs, self.size)
            candidates = []
            if chip:
                line = stripes.pop()
                if line:
                    if los is not None:
                        self.lines[i] = line
                    candidates.append((-1, line, chip))
            self.guides[i] = [s for s in stripes if s is not None]
            for k, tile in enumerate(yard_tags):
                guide = stripes[k]
                if guide:
                    candidates.append((k, guide, tile))
            # Allocate the LOS label first. Skip any other tags that would run into it.
            for key, ((a, b), (c, d)), tile in candidates:
                if field.view == "sideline":
                    if a in (0, dw - 1) or d <= b:
                        continue
                    fraction = cfg.guide_label_position * dh / (d - b)
                else:
                    if b in (0, dh - 1) or c <= a:
                        continue
                    fraction = cfg.guide_label_position * dw / (c - a)
                if fraction > 1:
                    continue
                x = round(a + fraction * (c - a)) - tile.w // 2
                y = round(b + fraction * (d - b)) - tile.h // 2
                stamp = Stamp(tile, x, y, 1.0)
                clear = 2 <= x <= dw - tile.w - 2 and 2 <= y <= dh - tile.h - 2
                against = [*self.graphics, *self.bounds[i], *self.bodies[i]]
                pad = round(5 * scale)
                rect = (x - pad, y - pad, x + tile.w + pad, y + tile.h + pad)
                if clear and not any(_intersects(rect, g) for g in against):
                    pending[key][i] = stamp
                    self.bounds[i].append(stamp.bounds)
        for items in pending.values():
            for i, alpha in _fade(list(items), cfg.fade_frames).items():
                items[i].alpha = alpha
                self.labels[i].append(items[i])

    def paint(self, frame: av.VideoFrame, i: int) -> None:
        if i in self.cards:
            card = self.cards[i]
            card.tile.blend(
                [oriented(_plane(frame, k), self.rotation) for k in range(3)],
                card.x,
                card.y,
                card.alpha,
            )
        if i not in self.alpha:
            if self.fallback:
                self.fallback.paint(frame, i, self.screen.get(i, 1.0))
            return
        alpha = self.alpha[i]
        planes = [oriented(_plane(frame, k), self.rotation) for k in range(3)]
        cfg = self.cfg
        mask = np.zeros_like(planes[0], order="C")
        hidden = (*self.graphics, *self.bounds[i], *self.bodies[i])

        def draw(stripes: list[Line], color: str, thickness: int, opacity: float) -> None:
            if not stripes:
                return
            mask.fill(0)
            for a, b in stripes:
                cv2.line(mask, a, b, 255, thickness, cv2.LINE_AA)
            for left, top, right, bottom in hidden:
                mask[max(0, int(top)) : round(bottom) + 1, max(0, int(left)) : round(right) + 1] = 0
            _blend(mask, planes, color, opacity * alpha)

        draw(self.guides[i], cfg.guide_color, self.stroke, cfg.guide_opacity)
        if i in self.first_down:
            draw([self.first_down[i]], cfg.first_down_color, self.stroke, cfg.line_opacity)
        if i in self.live.pockets:
            draw(
                self.live.pockets[i],
                cfg.guide_color,
                self.stroke,
                cfg.pocket_opacity * self.live.alpha[i],
            )
        if i in self.live.gaps:
            draw(self.live.gaps[i], cfg.gap_color, self.stroke, self.live.gain[i])
        for stamp in self.live.labels[i]:
            stamp.tile.blend(planes, stamp.x, stamp.y, stamp.alpha)
        if i in self.lines:
            draw([self.lines[i]], self.outline, self.stroke + 2, 0.62)
            draw([self.lines[i]], cfg.scrimmage_color, self.stroke, cfg.line_opacity)
        for label in self.labels[i]:
            label.tile.blend(planes, label.x, label.y, label.alpha)
        if self.map:
            self.map.paint(planes, i)
        if self.mapped and i in self.status:
            self.mapped.paint(frame, i, self.status[i])
