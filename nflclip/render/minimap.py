"""A fixed yard window for a shot. Dots disappear with their supporting foot observations."""

from collections import defaultdict
from math import ceil

from PIL import Image, ImageColor, ImageDraw, ImageFont

from ..field.geometry import LENGTH, WIDTH
from ..frames import ImageArray
from ..models import Box, FieldShot, Media, Segment, ShotTracks, Tackler
from ..settings import PACKAGE, DebugTheme, FieldTheme, MarkerTheme
from .map_tracks import map_tracks
from .markers import Tile, _fade, _intersects

ARROWS = {"right": "→", "left": "←", "up": "↑", "down": "↓"}


def _rgba(code: str, alpha: float) -> tuple[int, int, int, int]:
    r, g, b = ImageColor.getrgb(code)[:3]
    return r, g, b, round(255 * alpha)


class Minimap:
    """All layout measurements are in reference pixels, sampled twice for antialiasing."""

    def __init__(
        self,
        shot: Segment,
        field: FieldShot,
        tracks: ShotTracks,
        cfg: FieldTheme,
        debug: DebugTheme,
        markers: MarkerTheme,
        fmt: str,
        size: tuple[int, int],
        aspect: float,
        bodies: dict[int, list[Box]],
        active: list[int],
        media: Media,
        carriers: dict[int, str] | None = None,
        accent: str = "#ffca6b",
        resting: dict[int, tuple[float, float]] | None = None,
        tackler: Tackler | None = None,
    ):
        self.cfg = cfg
        self.outline = debug.panel
        self.accent = accent
        self.carriers = carriers or {}
        self.tackler = tackler if cfg.primary_tackler else None
        self.role_radius = 2 * cfg.map_role_radius
        self.fmt = fmt
        self.bounds: Box | None = None
        self.dots: dict[int, list[tuple[int, int, str, float, str]]] = defaultdict(list)
        self.alpha: dict[int, float] = {}
        dw, dh = size
        scale = min(dw, dh) / debug.reference
        margin = max(2, round(debug.margin * scale))
        absolute = field.reference == "absolute"
        f = field.formation
        vertical = field.view == "end_zone"
        dots = map_tracks(tracks, media, cfg, markers, absolute)
        all_points = [dot for values in dots.values() for dot in values]
        if not all_points:
            return
        # Fit once per shot so the dots move within a stable, undistorted yard window.
        xs = [p.x for p in all_points]
        ys = [p.y for p in all_points]
        if f:
            xs.append(f.scrimmage_x_yd)
        desired = cfg.endzone_span_yd if vertical else cfg.map_span_yd
        pad = 2 * cfg.map_padding_yd
        extent = max(max(xs) - min(xs) + pad, (max(ys) - min(ys) + pad) * desired / WIDTH)
        span = min(desired, ceil(max(cfg.map_min_span_yd, extent)))
        origin = round((max(xs) + min(xs) - span) / 2)
        if absolute:
            origin = max(0, min(int(LENGTH) - span, origin))
        depth = span * WIDTH / desired
        side = max(0.0, min(WIDTH - depth, (min(ys) + max(ys) - depth) / 2))
        far = side + depth
        # Preserve a consistent scale along both axes, including in portrait and anamorphic video.
        w = cfg.map_width * 2
        lo = 72 if vertical else 24
        hi = w - 24
        top = 78
        ppy = (hi - lo) / (depth if vertical else span)
        bottom = top + round(ppy * (span if vertical else depth))
        h = bottom + (24 if vertical and absolute else 54)
        legend = bool(self.carriers or self.tackler)
        if legend:
            h += 64
        self.size = (2 * round(w / 4 * scale / aspect), 2 * round(h / 4 * scale))
        tw, th = self.size
        if min(tw, th) < 80 or tw + margin * 2 > dw or th + margin * 2 > dh:
            return

        def xy(x: float, y: float) -> tuple[int, int]:
            if vertical:
                return round(lo + (y - side) * ppy), round(bottom - (x - origin) * ppy)
            return round(lo + (x - origin) * ppy), round(top + (y - side) * ppy)

        self.football = {
            i: xy(*pt)
            for i, pt in (resting or {}).items()
            if origin <= pt[0] <= origin + span and side <= pt[1] <= far
        }
        self.base = Image.new("RGBA", (w, h))
        d = ImageDraw.Draw(self.base)
        d.rounded_rectangle(
            (0, 0, w - 1, h - 1), radius=2 * debug.radius, fill=_rgba(debug.panel, cfg.map_opacity)
        )
        font = ImageFont.truetype(str(PACKAGE / "assets/fonts/Inter.ttf"), 36)
        font.set_variation_by_axes([32, 700])
        small = ImageFont.truetype(str(PACKAGE / "assets/fonts/Inter.ttf"), 30)
        small.set_variation_by_axes([32, 640])
        if legend:
            cy = h - 33
            d.line((lo, cy - 29, hi, cy - 29), fill=cfg.map_lines, width=2)
            if self.carriers:
                d.ellipse((40, cy - 13, 66, cy + 13), outline=accent, width=5)
                d.text((84, cy), "Carrier", font=small, fill=debug.primary, anchor="lm")
            if self.tackler:
                cx = w - 305
                d.polygon(
                    [(cx, cy - 16), (cx + 16, cy), (cx, cy + 16), (cx - 16, cy)],
                    outline=cfg.map_tackler_color,
                    width=5,
                )
                d.text((cx + 31, cy), "Likely tackler", font=small, fill=debug.primary, anchor="lm")
        title = "Field mapped" if absolute else "Local yards"

        label = ""
        if f and cfg.scrimmage:
            label = "Est. LOS"
            if absolute:
                yard = min(f.scrimmage_x_yd - 10, 110 - f.scrimmage_x_yd)
                label += f"  {yard:.0f} yd"
        if f and cfg.direction and f.direction:
            label += "  " + ARROWS[f.direction]
        if font.getlength(title + label) + 85 > w:
            title = "Mapped" if absolute else "Local"
        d.text((27, 41), title, fill=debug.primary, font=font, anchor="lm")
        if label:
            d.text((w - 27, 41), label, fill=cfg.scrimmage_color, font=font, anchor="rm")
        d.rectangle((lo, top, hi, bottom), fill=_rgba(cfg.grass, cfg.map_opacity))
        if absolute:
            for start, stop in ((0, 10), (110, LENGTH)):
                start, stop = max(origin, start), min(origin + span, stop)
                if start >= stop:
                    continue
                a, b = xy(start, side)
                c, e = xy(stop, far)
                d.rectangle(
                    (min(a, c), min(b, e), max(a, c), max(b, e)),
                    fill=_rgba(cfg.end_zone, cfg.map_opacity),
                )
        for n in range(origin, origin + span + 1):
            if n % 5 or (absolute and not 10 <= n <= 110):
                continue
            first, last = xy(n, side), xy(n, far)
            if n % 10 == 0:
                d.line([first, last], fill=cfg.map_lines, width=2)
                x, y = first
                space = top + 15 < y < bottom - 15 if vertical else lo + 15 < x < hi - 15
                if absolute and space:
                    yardage = min(n - 10, 110 - n)
                    at = (lo - 32, y) if vertical else (x, bottom + 24)
                    d.text(
                        at,
                        str(yardage) if yardage else "G",
                        font=small,
                        fill=debug.muted,
                        anchor="mm",
                    )
            else:
                d.line([first, xy(n, side + 1.5)], fill=cfg.map_lines, width=2)
                d.line([last, xy(n, far - 1.5)], fill=cfg.map_lines, width=2)
        d.rectangle((lo, top, hi, bottom), outline=cfg.map_lines, width=2)
        if not absolute:
            d.text((w // 2, bottom + 24), "10 yd grid", fill=debug.muted, anchor="mm", font=small)
        if cfg.scrimmage and f:
            d.line(
                [xy(f.scrimmage_x_yd, side), xy(f.scrimmage_x_yd, far)],
                fill=cfg.scrimmage_color,
                width=4,
            )
        visible: dict[str, dict[int, tuple[int, int, str]]] = defaultdict(dict)
        for frame, values in dots.items():
            for dot in values:
                x, y = xy(dot.x, dot.y)
                if lo <= x <= hi and top <= y <= bottom:
                    visible[dot.track][frame] = (x, y, dot.color)
        for tid, observations in visible.items():
            for i, alpha in _fade(sorted(observations), cfg.fade_frames).items():
                self.dots[i].append((*observations[i], alpha, tid))
        self.emphasis: dict[tuple[int, str], float] = {}
        for tid, observations in visible.items():
            indices = [
                i
                for i in sorted(observations)
                if self.carriers.get(i) == tid
                or (
                    self.tackler
                    and tid == self.tackler.track_id
                    and self.tackler.start_frame <= i < self.tackler.end_frame
                )
            ]
            for i, gain in _fade(indices, cfg.fade_frames).items():
                self.emphasis[i, tid] = gain
        visible_frames = [i for i in active if self.dots[i]]
        if not visible_frames:
            return
        # Stay in one corner. Slide below a network logo or above a score bar if necessary.
        candidates = []
        for x in (margin, dw - tw - margin):
            for y in (margin, dh - th - margin):
                rect = (x, y, x + tw, y + th)
                for g in shot.graphics_px:
                    if _intersects(rect, g):
                        y = (
                            round(g[3]) + margin // 2
                            if y < dh / 2
                            else round(g[1]) - th - margin // 2
                        )
                        rect = (x, y, x + tw, y + th)
                if y < 0 or y + th > dh or any(_intersects(rect, g) for g in shot.graphics_px):
                    continue
                clear = [
                    i for i in visible_frames if not any(_intersects(rect, b) for b in bodies[i])
                ]
                candidates.append((rect, clear))
        if candidates:
            # Prefer a corner that stays clear while highlighted players are in view.
            priority = {i for i, _ in self.emphasis}
            best, clear = max(
                candidates, key=lambda pair: len(pair[1]) + len(priority.intersection(pair[1]))
            )
            if clear:
                self.bounds = best
                self.alpha = _fade(clear, cfg.fade_frames)

    def paint(self, planes: list[ImageArray], i: int) -> None:
        if self.bounds is None or i not in self.alpha:
            return
        tile = self.base.copy()
        d = ImageDraw.Draw(tile)
        r = 2 * self.cfg.map_dots
        for x, y, color, alpha, _tid in sorted(
            self.dots[i], key=lambda dot: dot[-1] == self.carriers.get(i)
        ):
            if alpha < 1:
                bg = tile.getpixel((x, y))
                if isinstance(bg, tuple):
                    color = "#" + "".join(
                        f"{round(a * alpha + b * (1 - alpha)):02x}"
                        for a, b in zip(ImageColor.getrgb(color)[:3], bg[:3], strict=True)
                    )
            d.ellipse((x - r, y - r, x + r, y + r), fill=color, outline=self.outline, width=2)
        # Render outlines last so the selected roles remain visible in a dense formation.
        highlighted = [
            (x, y, color, tid) for x, y, color, _, tid in self.dots[i] if (i, tid) in self.emphasis
        ]
        for x, y, color, tid in sorted(
            highlighted, key=lambda dot: dot[-1] == self.carriers.get(i)
        ):
            carrier = tid == self.carriers.get(i)
            radius = self.role_radius if carrier else self.role_radius + 5
            layer = tile.copy()
            icon = ImageDraw.Draw(layer)
            ink = self.accent if carrier else self.cfg.map_tackler_color
            for size, shade, width in ((radius + 3, self.outline, 12), (radius, ink, 6)):
                if carrier:
                    icon.ellipse(
                        (x - size, y - size, x + size, y + size), outline=shade, width=width
                    )
                else:
                    icon.polygon(
                        [(x, y - size), (x + size, y), (x, y + size), (x - size, y)],
                        outline=shade,
                        width=width,
                    )
            dot = r + 2
            icon.ellipse(
                (x - dot, y - dot, x + dot, y + dot), fill=color, outline=self.outline, width=3
            )
            tile = Image.blend(tile, layer, self.emphasis[i, tid])
        d = ImageDraw.Draw(tile)
        if i in self.football:
            x, y = self.football[i]
            d.ellipse(
                (x - r - 2, y - r - 2, x + r + 2, y + r + 2),
                fill=self.accent,
                outline=self.outline,
                width=3,
            )
        mini = Tile.make(tile.resize(self.size, Image.Resampling.LANCZOS), self.fmt)
        mini.blend(planes, int(self.bounds[0]), int(self.bounds[1]), self.alpha[i])
