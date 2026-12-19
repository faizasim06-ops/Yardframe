"""Shot-local event strip and football annotations in display coordinates."""

import av
from PIL import Image, ImageColor, ImageDraw, ImageFont

from ..frames import ImageArray, oriented
from ..models import BallShot, Box, Media, Segment, ShotTracks
from ..settings import PACKAGE, DebugTheme, PlayTheme
from .debug import Tag, _plane
from .markers import Tile, _fade, _intersects

NAMES = {
    "snap": "Snap",
    "handoff": "Handoff",
    "release": "Release",
    "pitch": "Pitch",
    "catch": "Catch",
    "incompletion": "Incomplete",
    "tackle": "Tackle",
    "end": "End",
    "fumble": "Fumble",
    "recovery": "Recovery",
    "out_of_bounds": "Out",
    "touchdown": "Goal line",
}


class PlayLayer:
    def __init__(
        self,
        shot: Segment,
        tracks: ShotTracks,
        play: BallShot,
        media: Media,
        cfg: PlayTheme,
        theme: DebugTheme,
        fmt: str,
        tag: Tag | None,
    ):
        self.cfg, self.theme, self.media, self.fmt = cfg, theme, media, fmt
        self.graphics = shot.graphics_px
        self.events = play.events
        self.points = {p.frame: p for p in play.positions}
        self.owners = {p.frame: p for p in play.possession} if cfg.possession else {}
        self.carriers = {i: p.track_id for i, p in self.owners.items()}
        self.tackler = play.primary_tackler
        self.timeline: dict[int, Box] = {}
        w, h = (media.height, media.width) if media.rotation % 180 else (media.width, media.height)
        self.scale = min(w, h) / theme.reference
        self.ink = ImageColor.getrgb(cfg.accent)[:3]
        if not self.events or not cfg.timeline:
            return
        pad = max(2, round(self.scale * theme.margin))
        width = 2 * round(cfg.timeline_width * self.scale / 2)
        height = 2 * round(cfg.timeline_height * self.scale / 2)
        if width > w - 2 * pad or height < 26:
            return
        x = (w - width) // 2
        candidates = [(x, y, x + width, y + height) for y in (h - pad - height, pad)]
        reserved = [*self.graphics, *([tag.bounds] if tag else [])]
        choices = [b for b in candidates if not any(_intersects(b, g) for g in reserved)]
        if not choices:
            return
        bodies = [p for t in tracks.tracks if t.kind != "referee" for p in t.positions]
        box = min(choices, key=lambda b: sum(_intersects(b, p.box_px) for p in bodies))
        self.first = 0.0
        self.last = media.seconds_at(media.frame_count - 1)
        self.font = ImageFont.truetype(str(PACKAGE / "assets/fonts/Inter.ttf"), cfg.label_size * 2)
        self.font.set_variation_by_axes([32, 650])
        hidden = {p.frame for p in bodies if _intersects(box, p.box_px)}
        for i, p in self.points.items():
            cx, cy = p.center_px
            r = cfg.radius * self.scale
            if _intersects(box, (cx - r, cy - r, cx + r, cy + r)):
                hidden.add(i)
        self.timeline = {i: box for i in range(shot.start_frame, shot.end_frame) if i not in hidden}
        self.alpha = _fade(list(self.timeline), cfg.fade_frames)

    def status(self, i: int) -> str:
        if p := self.owners.get(i):
            label = "Inferred" if p.source == "inferred" else "Near ball"
            return f"{label}  ·  {p.team} {p.track_id.split('-')[-1]}"
        if point := self.points.get(i):
            if point.source == "visual" and point.phase == "flight":
                return "Likely flight"
            if point.source == "fit" and point.phase != "set":
                return "Fitted path"
            return {
                "flight": "In flight",
                "snap": "Snap",
                "held": "Ball visible",
                "loose": "Loose ball",
                "set": "Set ball",
            }[point.phase]
        if i < self.events[0].frame:
            return "Pre-snap"
        if (
            self.events[-1].kind in {"tackle", "out_of_bounds", "touchdown", "incompletion", "end"}
            and i > self.events[-1].frame
        ):
            return "Play ended"
        return "Ball unseen"

    def strip(self, planes: list[ImageArray], i: int) -> None:
        left, t, r, b = self.timeline[i]
        cfg = self.cfg
        w, h = cfg.timeline_width * 2, cfg.timeline_height * 2
        tile = Image.new("RGBA", (w, h))
        draw = ImageDraw.Draw(tile)
        draw.rounded_rectangle(
            (0, 0, w - 1, h - 1),
            radius=2 * self.theme.radius,
            fill=(*ImageColor.getrgb(self.theme.panel)[:3], 209),
        )
        end = w - 420
        draw.line((end, 26, end, h - 26), fill=self.theme.divider, width=2)
        draw.text(
            ((end + w) // 2, h // 2),
            self.status(i),
            fill=cfg.accent if i in self.owners else self.theme.primary,
            font=self.font,
            anchor="mm",
        )
        now = self.media.seconds_at(i)

        def tick(stamp: float) -> int:
            return round(
                38 + (end - 76) * (stamp - self.first) / max(0.001, self.last - self.first)
            )

        y = round(h * 0.77)
        draw.line((38, y, end - 38, y), fill=self.theme.divider, width=5)
        draw.line((38, y, tick(now), y), fill=cfg.accent, width=5)
        events = [e for e in self.events if e.frame <= i]
        labels = []
        room = end - 65
        for event in events[::-1]:
            mark = "≈" if event.inferred else ""
            label = f"{NAMES[event.kind]} {mark}{event.since_snap or 0.0:.2f}s"
            length = round(self.font.getlength(label))
            if length > room:
                break
            labels.append((label, length))
            room -= length + 38
        if not events:
            labels.append(("Time from snap", 0))
        x = 38
        for label, length in reversed(labels):
            draw.text(
                (x, round(h * 0.38)), label, font=self.font, anchor="lm", fill=self.theme.primary
            )
            x += length + 38
        for event in events:
            x = tick(event.seconds)
            draw.ellipse((x - 7, y - 7, x + 7, y + 7), fill=cfg.accent)
        tile = tile.resize((round(r - left), round(b - t)), Image.Resampling.LANCZOS)
        Tile.make(tile, self.fmt).blend(planes, round(left), round(t), self.alpha[i])

    def paint(self, frame: av.VideoFrame, i: int) -> None:
        cfg = self.cfg
        if i not in self.timeline and i not in self.points:
            return
        planes = [oriented(_plane(frame, k), self.media.rotation) for k in range(3)]
        if i in self.timeline:
            self.strip(planes, i)
        point = self.points.get(i)
        if not point or not (cfg.ball_marker or cfg.ball_trail):
            return
        cx, cy = point.center_px
        radius = max(4.0, cfg.radius * self.scale, point.diameter_px * 0.68)
        path = [(cx, cy, 1.0)]
        if cfg.ball_trail and point.phase in {"flight", "snap", "loose"}:
            j = i - 1
            while j in self.points and self.points[j].phase == point.phase:
                age = (self.media.seconds_at(i) - self.media.seconds_at(j)) / cfg.trail_seconds
                if age >= 1:
                    break
                path.append((*self.points[j].center_px, 1.0 - age))
                j -= 1
        if not cfg.ball_marker and len(path) == 1:
            return
        pad = round(radius) + 4
        left = round(min(x for x, _, _ in path)) - pad
        top = round(min(y for _, y, _ in path)) - pad
        w = 2 * round((max(x for x, _, _ in path) - left + pad) / 2)
        h = 2 * round((max(y for _, y, _ in path) - top + pad) / 2)
        if any(_intersects((left, top, left + w, top + h), g) for g in self.graphics):
            return
        ss = 3
        tile = Image.new("RGBA", (ss * w, ss * h))
        draw = ImageDraw.Draw(tile)
        stroke = max(3, round(cfg.stroke * self.scale * ss))
        for j in range(len(path) - 1, 0, -1):
            x, y, a = path[j]
            u, v, _ = path[j - 1]
            draw.line(
                ((x - left) * ss, (y - top) * ss, (u - left) * ss, (v - top) * ss),
                width=stroke,
                fill=(*self.ink, round(210 * a)),
            )
        if cfg.ball_marker:
            x = (cx - left) * ss
            y = (cy - top) * ss
            for edge, ink in ((ss, (12, 22, 32, 192)), (0, (*self.ink, 255))):
                size = radius * ss + edge
                arcs = (
                    [(a, a + 55) for a in range(0, 360, 90)]
                    if point.source == "fit" and point.phase != "set"
                    else [(0, 360)]
                )
                for start, stop in arcs:
                    draw.arc(
                        (x - size, y - size, x + size, y + size),
                        start,
                        stop,
                        fill=ink,
                        width=stroke + 2 * edge,
                    )
        tile = tile.resize((w, h), Image.Resampling.LANCZOS)
        Tile.make(tile, self.fmt).blend(planes, left, top, 0.76 if point.source == "fit" else 1.0)
