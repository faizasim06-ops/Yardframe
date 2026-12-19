"""Cut-corner lettering for the two play calls, in a 20 by 30 unit grid."""

from PIL import Image, ImageDraw, ImageFont

from ..settings import PACKAGE

# Outer contour followed by any counters. Slant is applied in grid space.
GLYPHS = {
    "P": [
        [(0, 0), (16, 0), (20, 4), (20, 15), (16, 19), (7, 19), (7, 30), (0, 30)],
        [(7, 6), (13, 6), (13, 13), (7, 13)],
    ],
    "A": [
        [(0, 30), (5, 0), (16, 0), (21, 30), (14, 30), (13, 24), (8, 24), (7, 30)],
        [(9, 18), (10, 7), (11, 7), (12, 18)],
    ],
    "S": [
        [
            (4, 0),
            (16, 0),
            (20, 4),
            (20, 9),
            (13, 9),
            (13, 6),
            (7, 6),
            (7, 11),
            (16, 13),
            (20, 17),
            (20, 26),
            (16, 30),
            (4, 30),
            (0, 26),
            (0, 21),
            (7, 21),
            (7, 24),
            (13, 24),
            (13, 19),
            (4, 17),
            (0, 13),
            (0, 4),
        ]
    ],
    "R": [
        [
            (0, 0),
            (16, 0),
            (20, 4),
            (20, 14),
            (16, 18),
            (21, 30),
            (13, 30),
            (9, 19),
            (7, 19),
            (7, 30),
            (0, 30),
        ],
        [(7, 6), (13, 6), (13, 13), (7, 13)],
    ],
    "U": [
        [(0, 0), (7, 0), (7, 24), (13, 24), (13, 0), (20, 0), (20, 26), (16, 30), (4, 30), (0, 26)]
    ],
    "N": [
        [(0, 0), (7, 0), (14, 16), (14, 0), (20, 0), (20, 30), (13, 30), (6, 14), (6, 30), (0, 30)]
    ],
}


def title(
    draw: ImageDraw.ImageDraw, word: str, x: float, y: float, height: float, ink: str, paper: str
) -> float:
    step = height / 30
    for k, letter in enumerate(word.upper()):
        for j, path in enumerate(GLYPHS[letter]):
            draw.polygon(
                [(x + step * (k * 22.5 + u + (30 - v) * 0.17), y + step * v) for u, v in path],
                fill=paper if j else ink,
            )
    return x + step * (len(word) * 22.5 + 3)


def type_line(
    im: Image.Image,
    text: str,
    x: int,
    y: int,
    size: int,
    color: str,
    width: int,
    weight: int = 680,
    compression: float = 0.88,
) -> None:
    """Fit a condensed line by its ink bounds, anchored at left / vertical center."""
    if width <= 0 or not text:
        return
    font = ImageFont.truetype(str(PACKAGE / "assets/fonts/Inter.ttf"), max(2, size))
    font.set_variation_by_axes([32, weight])
    a, b, c, d = font.getbbox(text)
    glyphs = Image.new("RGBA", (max(1, round(c - a)), max(1, round(d - b))))
    ImageDraw.Draw(glyphs).text((-a, -b), text, font=font, fill=color)
    w = min(width, max(1, round(glyphs.width * compression)))
    im.alpha_composite(
        glyphs.resize((w, glyphs.height), Image.Resampling.LANCZOS), (x, y - glyphs.height // 2)
    )
