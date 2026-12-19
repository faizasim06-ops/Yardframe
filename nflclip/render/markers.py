"""Field-aligned foot rings with a screen-space fallback and optional sparse track IDs."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import av
import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageColor, ImageDraw, ImageFont

from ..frames import ImageArray, oriented
from ..models import Box, FieldShot, Media, Position, Segment, ShotTracks, Track, Transform
from ..settings import PACKAGE, DebugTheme, MarkerTheme
from .debug import Tag, _plane


@dataclass
class Tile:
    w: int
    h: int
    layers: list[tuple[ImageArray, NDArray[np.float32]]]

    @classmethod
    def make(cls, image: Image.Image, fmt: str) -> "Tile":
        pixels = np.asarray(image)
        h, w = pixels.shape[:2]
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(pixels[:, :, :3]), format="rgb24")
        frame = frame.reformat(format=fmt)
        layers = []
        for k in range(3):
            plane = _plane(frame, k).copy()
            mask = cv2.resize(pixels[:, :, 3], plane.shape[::-1], interpolation=cv2.INTER_AREA)
            layers.append((plane, (mask / 255).astype(np.float32)))
        return cls(w, h, layers)

    def blend(self, planes: list[ImageArray], x: int, y: int, alpha: float) -> None:
        for plane, (pixels, mask) in zip(planes, self.layers, strict=True):
            h, w = pixels.shape
            step = self.w // w
            x0, y0 = x // step, y // step
            x1, y1 = max(0, x0), max(0, y0)
            roi = plane[y1 : max(0, y0 + h), x1 : max(0, x0 + w)]
            if not roi.size:
                continue
            patch = np.s_[y1 - y0 : y1 - y0 + roi.shape[0], x1 - x0 : x1 - x0 + roi.shape[1]]
            a = alpha * mask[patch]
            roi[:] = np.rint(roi * (1 - a) + pixels[patch] * a).astype(np.uint8)


def ground_axes(p: Position, h: Transform) -> tuple[float, float, float] | None:
    """The singular vectors and values of the local derivative map a circle to an ellipse."""
    foot = p.field_yd or p.local_yd
    if foot is None:
        return None
    m = np.asarray(h)
    depth = m[2, 0] * foot[0] + m[2, 1] * foot[1] + m[2, 2]
    if abs(depth) < 1e-7:
        return None
    jac = (m[:2, :2] - np.outer(p.foot_px, m[2, :2])) / depth
    u, s, _ = np.linalg.svd(jac)
    if s[1] < 1e-6:
        return None
    angle = (np.degrees(np.arctan2(u[1, 0], u[0, 0])) + 90) % 180 - 90
    return float(s[0]), float(s[1]), float(angle)


@lru_cache(maxsize=768)
def _ring(
    rx: int,
    ry: int,
    scale: float,
    color: str,
    official: bool,
    theme: MarkerTheme,
    fmt: str,
    tilt: int = 0,
) -> Tile:
    # Leave the back of the ellipse open where shoes obscure the paint.
    ss = 4
    ink = max(1, round(theme.stroke * scale * ss))
    edge = max(1, round(theme.outline * scale * ss))
    pad = round((ink + 2 * edge) / ss) + 2
    w, h = 2 * (rx + pad), 2 * (ry + pad)
    tile = Image.new("RGBA", (ss * w, ss * h))
    draw = ImageDraw.Draw(tile)
    arcs = [(-56, 236)] if not official else [(a, a + 32) for a in range(-56, 236, 48)]
    for thickness, shade, alpha in ((ink + 2 * edge, theme.outline_color, 185), (ink, color, 255)):
        inset = ss * pad - thickness // 2
        for start, end in arcs:
            draw.arc(
                (inset, inset, w * ss - inset, h * ss - inset),
                start,
                end,
                fill=(*ImageColor.getrgb(shade), alpha),
                width=thickness,
            )
    if tilt:
        tile = tile.rotate(-tilt, expand=True, resample=Image.Resampling.BILINEAR)
        w, h = 2 * round(tile.width / (2 * ss)), 2 * round(tile.height / (2 * ss))
    return Tile.make(tile.resize((w, h), Image.Resampling.LANCZOS), fmt)


@lru_cache(maxsize=64)
def _label(text: str, color: str, size: int, fmt: str, debug: DebugTheme) -> Tile:
    font = ImageFont.truetype(str(PACKAGE / "assets/fonts/Inter.ttf"), 2 * size)
    font.set_variation_by_axes([32, 690])
    w = 2 * round((font.getlength(text) / 2 + size * 1.2) / 2)
    h = 2 * round(0.78 * size)
    image = Image.new("RGBA", (w * 2, h * 2))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle(
        (0, 0, w * 2 - 1, h * 2 - 1),
        radius=min(debug.radius, size // 2),
        fill=(*ImageColor.getrgb(debug.panel), round(255 * debug.opacity)),
    )
    draw.text((w, h), text, font=font, fill=color, anchor="mm")
    return Tile.make(image.resize((w, h), Image.Resampling.LANCZOS), fmt)


def _obstructed(x: float, y: float, bodies: list[Box]) -> bool:
    """Hide a foot anchor inside another person's torso, often a truncated box in a pile."""
    return any(
        left + (right - left) * 0.08 < x < right - (right - left) * 0.08
        and top < y < bottom - (bottom - top) * 0.13
        for left, top, right, bottom in bodies
    )


def _intersects(a: Box, b: Box) -> bool:
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


@dataclass
class Stamp:
    tile: Tile
    x: int
    y: int
    alpha: float

    @property
    def bounds(self) -> Box:
        return self.x, self.y, self.x + self.tile.w, self.y + self.tile.h


def _fade(indices: list[int], frames: int) -> dict[int, float]:
    """Fade independently on each contiguous visible interval, including graphics occlusions."""
    out: dict[int, float] = {}
    for i in indices:
        out[i] = min(1.0, out.get(i - 1, 0.0) + 1 / frames)
    for i in reversed(indices):
        out[i] = min(out[i], out.get(i + 1, 0.0) + 1 / frames)
    return out


class Markers:
    def __init__(
        self,
        shot: Segment,
        tracks: ShotTracks,
        media: Media,
        theme: MarkerTheme,
        debug: DebugTheme,
        fmt: str,
        tag: Tag | None,
        panels: dict[int, list[Box]] | None = None,
        field: FieldShot | None = None,
        carriers: dict[int, str] | None = None,
        accent: str = "#ffcf70",
    ):
        self.rotation = media.rotation
        self.stamps: dict[int, list[Stamp]] = defaultdict(list)
        dw, dh = (media.height, media.width) if self.rotation % 180 else (media.width, media.height)
        scale = min(dw, dh) / debug.reference
        aspect = float(media.sample_aspect_ratio)
        if self.rotation % 180:
            aspect = 1 / aspect
        reserved = list(shot.graphics_px)
        panels = panels or {}
        poses = {f.frame: f.yard_to_pixel for f in field.frames if f.yard_to_pixel} if field else {}
        gains = _fade(list(poses), theme.fade_frames)
        if tag:
            tx, ty, tile, _ = tag.layers[0]
            reserved.append((tx, ty, tx + tile.shape[1], ty + tile.shape[0]))
        bodies: dict[int, list[Box]] = defaultdict(list)
        for track in tracks.tracks:
            for p in track.positions:
                bodies[p.frame].append(p.box_px)
        carriers = carriers or {}
        featured: set[str] = set()
        if theme.track_ids:
            for team in tracks.palette:
                pool = [t for t in tracks.tracks if t.team == team]
                if pool:
                    featured.add(max(pool, key=_strength).id)
        pending: dict[str, dict[int, Stamp]] = defaultdict(dict)
        for track in tracks.tracks:
            ref = track.kind == "referee"
            if ref and not theme.referees:
                continue
            if not ref and not track.team:
                continue
            color = theme.official_color if ref else tracks.palette[track.team or ""]
            rings = {}
            for p in track.positions:
                carrier = carriers.get(p.frame) == track.id
                if not (carrier or ref or theme.players):
                    continue
                if p.confidence < theme.show_threshold:
                    continue
                x, y = p.foot_px
                if _obstructed(x, y, bodies[p.frame]):
                    continue
                height = p.box_px[3] - p.box_px[1]
                r = min(
                    theme.max_radius * scale,
                    max(theme.min_radius * scale, height * theme.radius_fraction),
                )
                major, minor, tilt = r / aspect, r * theme.aspect, 0
                pose = poses.get(p.frame)
                axes = ground_axes(p, pose) if pose else None
                if axes:
                    a, b, theta = axes
                    gain = gains[p.frame]
                    length = min(
                        theme.max_radius * scale / aspect,
                        max(theme.min_radius * scale / aspect, theme.field_radius_yd * a),
                    )
                    major += gain * (length - major)
                    minor += gain * (length * b / a - minor)
                    tilt = 2 * round(theta * gain / 2)
                rx = max(2, min(dw, round(major)))
                ry = max(1, min(dh, round(minor)))
                ring = _ring(
                    rx,
                    ry,
                    scale * 1.45 if carrier else scale,
                    accent if carrier else color,
                    ref,
                    theme,
                    fmt,
                    tilt,
                )
                stamp = Stamp(
                    ring,
                    round(x) - ring.w // 2,
                    round(y) - ring.h // 2,
                    0.98 if carrier else theme.opacity,
                )
                if (
                    y - ry < 0
                    or y + ry >= dh
                    or any(_intersects(stamp.bounds, g) for g in reserved)
                    or any(_intersects(stamp.bounds, g) for g in panels.get(p.frame, []))
                ):
                    continue
                rings[p.frame] = stamp
                if theme.track_ids and (track.id in featured or ref):
                    text = "REF" if ref else f"{track.team}  {track.id.split('-')[-1]}"
                    label = _label(text, color, max(9, round(theme.label_size * scale)), fmt, debug)
                    pending[track.id][p.frame] = Stamp(
                        label,
                        max(0, min(dw - label.w, round(x) - label.w // 2)),
                        stamp.y + ring.h,
                        1.0,
                    )
            for i, alpha in _fade(list(rings), theme.fade_frames).items():
                rings[i].alpha *= alpha
                self.stamps[i].append(rings[i])
        # Reserve all bodies, status, graphics and rings before considering an ID.
        for labels in pending.values():
            show = []
            for i, item in labels.items():
                bounds = item.bounds
                if bounds[0] < 0 or bounds[2] > dw or bounds[3] > dh:
                    continue
                if any(_intersects(bounds, r) for r in reserved + bodies[i] + panels.get(i, [])):
                    continue
                if not any(_intersects(bounds, s.bounds) for s in self.stamps[i]):
                    show.append(i)
            for i, alpha in _fade(show, theme.fade_frames).items():
                labels[i].alpha = alpha
                self.stamps[i].append(labels[i])

    def paint(self, frame: av.VideoFrame, index: int) -> None:
        if index not in self.stamps:
            return
        planes = [oriented(_plane(frame, k), self.rotation) for k in range(3)]
        for stamp in self.stamps[index]:
            stamp.tile.blend(planes, stamp.x, stamp.y, stamp.alpha)


def _strength(track: Track) -> float:
    return (track.team_confidence or 0.0) * sum(p.confidence for p in track.positions)
