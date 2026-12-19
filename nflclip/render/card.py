"""Compact play grades in a shot-local slot, with time-based entry and exit."""

from PIL import Image, ImageDraw

from ..grading.run import highlights
from ..metrics.window import ENDS
from ..models import BallShot, Box, Grade, GradeComponent, GradeShot, Media, Segment
from ..settings import CardTheme, DebugTheme
from .lettering import type_line
from .markers import Stamp, Tile, _fade, _intersects


def metric(g: Grade) -> str:
    def value(c: GradeComponent) -> str:
        raw = c.measurement.value
        if isinstance(raw, bool):
            return "Yes" if raw else "No"
        return f"{raw:.2f}" if c.unit == "s" else f"{raw:.1f}"

    c = g.components[0]
    peers = [item.measurement.value for item in g.components if item.metric == c.metric]
    if len(peers) > 1:
        avg = sum(float(v) for v in peers) / len(peers)
        if isinstance(peers[0], bool):
            return f"{c.label}  {avg:.0%}"
        return f"Avg {c.label.lower()}  {avg:.1f} {c.unit}".strip()
    return f"{c.label}  {value(c)} {c.unit}".strip()


def track_name(g: Grade) -> str:
    return f"{g.role.upper()}  {g.track_id.split('-')[-1]}"


def card_frames(shot: Segment, media: Media, play: BallShot, style: CardTheme) -> list[int]:
    clock = media.seconds_at
    stop = clock(shot.end_frame)
    end = next((e for e in play.events if e.kind in ENDS), None)
    snap = next((e for e in play.events if e.kind == "snap"), None)
    if not snap:
        return []
    start = (
        stop - style.short_seconds if not end else min(stop - style.short_seconds, clock(end.frame))
    )
    start = max(clock(snap.frame), start)
    return [
        i for i in range(snap.frame, shot.end_frame) if start <= clock(i) < start + style.seconds
    ]


def raster(rows: list[Grade], finished: bool, cfg: CardTheme, d: DebugTheme) -> Image.Image:
    w = 956
    image = Image.new("RGBA", (w, 104 + 116 * len(rows)), d.panel)
    draw = ImageDraw.Draw(image)
    draw.polygon([(0, 0), (627, 0), (609, 104), (0, 104)], fill=d.primary)
    draw.polygon([(627, 0), (w, 0), (w, 104), (609, 104)], fill=cfg.offense)
    type_line(image, "PLAY GRADES" if finished else "PARTIAL GRADES", 30, 52, 62, d.panel, 546, 900)
    type_line(image, "OUT OF 100", 680, 52, 40, d.panel, 240, 820)
    for k, g in enumerate(rows):
        y = 104 + 116 * k
        if k:
            draw.line((24, y, w - 24, y), fill=d.divider, width=2)
        type_line(
            image,
            str(g.score),
            28,
            y + 58,
            72,
            cfg.offense if g.low_confidence else d.primary,
            128,
            880,
        )
        type_line(image, g.role.upper(), 190, y + 36, 42, d.primary, 310, 790)
        type_line(image, "TRACK " + g.track_id.split("-")[-1], 190, y + 82, 30, d.muted, 300, 650)
        type_line(
            image, metric(g), 539, y + (38 if g.low_confidence else 58), 42, d.primary, 385, 600
        )
        if g.low_confidence:
            type_line(image, "LOW CONFIDENCE", 539, y + 85, 30, cfg.offense, 385, 760)
    return image


def place_card(
    shot: Segment,
    media: Media,
    play: BallShot,
    grades: GradeShot,
    cfg: CardTheme,
    debug: DebugTheme,
    fmt: str,
    size: tuple[int, int],
    bounds: dict[int, list[Box]],
    bodies: dict[int, list[Box]],
) -> dict[int, Stamp]:
    rows = highlights(grades, cfg.max_rows)
    if not cfg.end_card or not rows:
        return {}
    frames = card_frames(shot, media, play, cfg)
    if not frames:
        return {}
    width, height = size
    scale = min(size) / debug.reference
    margin = max(2, round(scale * debug.margin))
    w = 2 * round(scale * cfg.width / 2)
    h = 2 * round(scale * (cfg.header + len(rows) * cfg.row_height) / 2)
    if (
        min(w, h) < 36
        or w * h > width * height / 4
        or w + 2 * margin > width
        or h + 2 * margin > height
    ):
        return {}
    # Reserve the complete slide path. Other text and TV graphics are hard exclusions.
    travel = 2 * round(margin / 2)
    choices = []
    for left in (True, False):
        x = margin if left else width - w - margin
        for y in (margin, height - h - margin, *range(2 * margin, height - h - margin, margin)):
            rect: Box = (x - travel if left else x, y, x + w if left else x + w + travel, y + h)
            if any(_intersects(rect, g) for g in shot.graphics_px):
                continue
            clear = [i for i in frames if not any(_intersects(rect, b) for b in bounds[i])]
            if not clear:
                continue
            free = [i for i in clear if not any(_intersects(rect, b) for b in bodies[i])]
            choices.append((len(free), x, y, free))
    if not choices:
        return {}
    _, x, y, visible = max(choices, key=lambda c: c[0])
    finished = any(e.kind in ENDS for e in play.events)
    tile = Tile.make(
        raster(rows, finished, cfg, debug).resize((w, h), Image.Resampling.LANCZOS), fmt
    )
    stamps = {}
    for i, a in _fade(visible, debug.fade_frames).items():
        t = min(1.0, (media.seconds_at(i) - media.seconds_at(frames[0])) / cfg.slide_seconds)
        offset = 2 * round(travel * (1 - t) ** 3 / 2)
        stamp = Stamp(tile, x + (-offset if x == margin else offset), y, a * cfg.opacity)
        stamps[i] = stamp
        bounds[i].append(stamp.bounds)
    return stamps
