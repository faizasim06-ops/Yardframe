"""One local film sheet. Each diagram is restricted to a single camera and play."""

from math import ceil, floor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageColor, ImageDraw

from ..field.geometry import HASH, MID, WIDTH
from ..grading.run import highlights
from ..metrics.motion import intervals
from ..metrics.window import Window
from ..models import Grade, Report
from ..settings import Settings
from .card import metric, track_name
from .lettering import title, type_line
from .markers import _intersects
from .play import NAMES


def diagram(image: Image.Image, r: Report, k: int, rows: list[Grade], cfg: Settings) -> None:
    assert r.tracking and r.ball and r.field
    shot = r.analysis.segments[k]
    section = r.field.shots[k]
    b = r.ball.shots[k]
    w = Window(shot, r.analysis.media, r.tracking.shots[k], section, b, cfg.metrics)
    paper = cfg.debug.primary
    colors = cfg.cards
    left, top, wide, high = 56, 260, 890, 562
    view = Image.new("RGBA", (wide, high), colors.field)
    draw = ImageDraw.Draw(view)
    f = w.form
    if not f or not w.dx or not f.offense or not w.paths:
        type_line(view, "Field positions unavailable", 40, high // 2, 35, paper, wide - 80)
        image.alpha_composite(view, (left, top))
        return
    # Offense moves up. A single scale preserves angles and lateral spacing.
    scale = (wide - 42) / WIDTH
    baseline = round(high * 0.60)

    def xy(x: float, y: float) -> tuple[int, int]:
        return round(wide / 2 + scale * (y - WIDTH / 2) * (w.dx or 1)), round(
            baseline - scale * (x - f.scrimmage_x_yd) * (w.dx or 1)
        )

    lo = floor(f.scrimmage_x_yd - high / scale)
    hi = ceil(f.scrimmage_x_yd + high / scale)
    for yard in range(lo, hi):
        y = xy(yard, 0)[1]
        if not 0 <= y < high:
            continue
        if yard % 5 == 0:
            draw.line((21, y, wide - 21, y), fill="#47706a", width=1)
        for offset in (-1, 1):
            x = wide // 2 + round(offset * scale * (MID - HASH))
            draw.line((x - 5, y, x + 5, y), fill="#688985", width=2)
        if yard % 10 == 0 and section.reference == "absolute" and 10 <= yard <= 110:
            number = str(min(yard - 10, 110 - yard))
            for x in (38, wide - 72):
                type_line(view, number, x, y - 15, 21, "#97b2a8", 46, 700)
    for x in (21, wide - 21):
        draw.line((x, 0, x, high), fill="#a0b9ad", width=2)
    for x in range(21, wide - 21, 18):
        draw.line((x, baseline, x + 9, baseline), fill=paper, width=2)
    selected = {row.track_id for row in rows}
    heads = []
    canvas = np.array(view)
    for tid in sorted(w.paths, key=lambda tid: tid in selected):
        if tid not in w.teams:
            continue
        path = w.paths[tid]
        runs = [a for a in intervals(path, w.clock, w.cfg, path) if len(a) > 1]
        if not runs:
            continue
        offense = w.teams[tid] == f.offense
        fg = colors.offense if offense else colors.defense
        ink = fg if tid in selected else ("#ad9961" if offense else "#51848e")
        last = None
        for block in runs:
            pts = [xy(path[i].x, path[i].y) for i in block]
            # Antialias the paths. Never connect gaps in the calibrated samples.
            cv2.polylines(
                canvas,
                [np.asarray(pts, dtype=np.int32)],
                False,
                ImageColor.getcolor(ink, "RGBA"),
                4 if tid in selected else 1,
                cv2.LINE_AA,
            )
            for pt in pts:
                if 5 <= pt[0] < wide - 5 and 5 <= pt[1] < high - 5:
                    last = pt
        if last is None:
            continue
        a = path[runs[0][0]]
        x, y = xy(a.x, a.y)
        radius = 7 if tid in selected else 4
        cv2.circle(
            canvas, (x, y), radius, ImageColor.getcolor(colors.field, "RGBA"), -1, cv2.LINE_AA
        )
        cv2.circle(canvas, (x, y), radius, ImageColor.getcolor(ink, "RGBA"), 2, cv2.LINE_AA)
        if tid in selected:
            heads.append((last, tid, fg))
    view = Image.fromarray(canvas)
    draw = ImageDraw.Draw(view)
    used: list[tuple[int, int, int, int]] = []
    for (x, y), tid, fg in heads:
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=fg)
        for u, v in (
            (34, -24),
            (-34, -24),
            (34, 28),
            (-34, 28),
            (0, 56),
            (0, -56),
            (76, 0),
            (-76, 0),
        ):
            cx, cy = x + u, y + v
            rect = (cx - 22, cy - 16, cx + 22, cy + 16)
            if not (23 < cx < wide - 23 and 18 < cy < high - 18) or any(
                _intersects(rect, g) for g in used
            ):
                continue
            used.append(rect)
            draw.line((x, y, cx, cy), fill=fg, width=2)
            draw.rectangle(rect, fill=fg)
            type_line(view, tid.split("-")[-1], cx - 13, cy, 23, cfg.debug.panel, 29, 850, 1)
            break
    image.alpha_composite(view, (left, top))


def sheet(r: Report, cfg: Settings) -> Image.Image:
    colors = cfg.cards
    ink = cfg.debug.panel
    paper = cfg.debug.primary
    muted = cfg.debug.muted
    accent = colors.offense
    image = Image.new("RGBA", (1600, 1000), ink)
    d = ImageDraw.Draw(image)

    def line(
        text: str,
        x: int,
        y: int,
        size: int,
        color: str = paper,
        width: int = 550,
        weight: int = 680,
    ) -> None:
        type_line(image, text, x, y, size, color, width, weight)

    d.rectangle((0, 0, 1599, 9), fill=accent)
    line("NFL CLIP ANALYZER", 56, 53, 29, paper, 380, 870)
    line("FILM REVIEW", 1344, 53, 28, accent, 195, 780)
    d.line((56, 89, 1544, 89), fill=cfg.debug.divider, width=2)
    n = r.summary_segment
    if not n or not r.ball or not r.tracking or not r.field:
        line("NO VERIFIED PLAY", 56, 310, 86, paper, 1350, 890)
        line("No supported snap and field sequence. Grades withheld.", 58, 412, 40, muted, 1450)
        line(
            f"{len(r.analysis.segments)} camera segments     /     {r.output.frame_count} frames",
            58,
            492,
            30,
            muted,
            1300,
        )
        return image
    k = n - 1
    b = r.ball.shots[k]
    g = r.grades.shots[k] if r.grades else None
    rows = highlights(g, 5) if g else []
    kinds = {e.kind for e in b.events}
    play = "PASS" if "release" in kinds else "RUN" if {"handoff", "pitch"} & kinds else ""
    if play:
        x = title(d, play, 56, 120, 66, paper, ink)
        text = (
            "Caught"
            if "catch" in kinds
            else "Handoff"
            if "handoff" in kinds
            else "Pitch"
            if "pitch" in kinds
            else "Release"
        )
        if "incompletion" in kinds:
            text = "Incomplete"
        if "tackle" in kinds:
            text += "   /   Tackle"
        line(text, round(x) + 38, 153, 43, muted, 610)
    else:
        line("SNAP DETECTED", 56, 153, 58, paper, 780, 880)
    line(f"SHOT   {n:02d}", 988, 147, 34, paper, 255, 850)
    timed = next((e for e in b.events if e.kind == "snap"), None)
    if timed:
        line(f"Snap at {timed.seconds:.2f} s", 1215, 147, 34, muted, 310)
    line("TRACKED PATHS     /     OFFENSE MOVES UP", 56, 228, 23, muted, 730, 780)
    diagram(image, r, k, rows, cfg)
    d.rectangle((985, 260, 1544, 317), fill=paper)
    line("ROLE  +  TRACK ID", 1008, 289, 25, ink, 360, 820)
    line("GRADE", 1435, 289, 25, ink, 100, 840)
    for j, row in enumerate(rows):
        y = 317 + j * 101
        d.line((985, y + 100, 1544, y + 100), fill="#414d54", width=2)
        line(track_name(row), 1008, y + 32, 32, paper, 258, 790)
        line(metric(row), 1008, y + 70, 25, muted, 380, 540)
        if row.low_confidence:
            line("LOW CONF.", 1281, y + 33, 20, accent, 115, 790)
        line(f"{row.score:02d}", 1435, y + 51, 53, accent if row.low_confidence else paper, 99, 870)
    if not rows:
        line("No supported role grades", 1008, 396, 32, muted, 500)
    for x, t, color in [
        (56, "Offense", colors.offense),
        (236, "Defense", colors.defense),
        (420, "Scrimmage", paper),
    ]:
        d.line((x, 857, x + 29, 857), fill=color, width=5)
        line(t, x + 41, 857, 24, muted, 152)
    line("Rings mark first positions", 661, 857, 22, muted, 285, 540)
    line("Model estimates   /   0\u2013100", 988, 857, 23, muted, 510, 600)
    d.line((56, 896, 1544, 896), fill=cfg.debug.divider, width=2)
    for j, e in enumerate(b.events[:6]):
        x = 56 + j * 250
        line(NAMES.get(e.kind, e.kind).upper(), x, 929, 20, accent, 225, 800)
        line(f"{'~' if e.inferred else ''}{e.seconds:.2f} s", x, 965, 27, paper, 225, 670)
    return image


def save_summary(r: Report, cfg: Settings, path: Path) -> None:
    sheet(r, cfg).convert("RGB").save(path, format="PNG")
