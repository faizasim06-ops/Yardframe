"""A small, display-oriented segment tag. Blend only the affected YUV plane regions."""

from dataclasses import dataclass

import av
import cv2
import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageColor, ImageDraw, ImageFont

from ..frames import ImageArray, oriented
from ..models import Corner, Media, Segment, ShotTracks
from ..settings import PACKAGE, DebugTheme

LABELS = {
    "wide_game": "Wide game view",
    "graphic": "Graphic",
    "tight": "Tight shot",
    "sideline": "Sideline",
    "crowd": "Crowd",
    "unknown": "Unknown view",
    "replay": "Replay",
}


def _raster(
    segment: Segment,
    media: Media,
    theme: DebugTheme,
    tracks: ShotTracks | None = None,
    status: str | None = None,
) -> tuple[ImageArray, int]:
    scale = min(media.width, media.height) / theme.reference
    margin = max(2, round(theme.margin * scale))
    font_size = max(theme.minimum_font_size, round(theme.font_size * scale))
    unit = font_size / theme.font_size
    px = round(theme.padding_x * unit)
    py = round(theme.padding_y * unit)
    prefix = f"SHOT {segment.index:02d}"
    label = LABELS[segment.view]
    if segment.playback == "possible_replay":
        label = "Possible replay"
    elif segment.playback == "possible_slow_motion":
        label += "  /  Speed uncertain"
    if tracks:
        if tracks.status == "tracked":
            label = "Screen space only" if tracks.palette else "Team colors uncertain"
        elif tracks.status == "unavailable":
            label = "Tracking unavailable"
        elif tracks.status == "no_tracks":
            label = "No reliable tracks"
        elif segment.playback == "possible_replay":
            label = "Possible replay  /  Paused"
        elif segment.playback == "possible_slow_motion":
            label = "Speed uncertain  /  Paused"
        else:
            label += "  /  Paused"
    if status:
        label = status
    # Supersample glyphs, separator and corners for small screens.
    font = ImageFont.truetype(str(PACKAGE / "assets/fonts/Inter.ttf"), font_size * 2)
    font.set_variation_by_axes([32, 640])
    split = px + round(font.getlength(prefix) / 2) + px
    width = split + 2 * px + round(font.getlength(label) / 2)
    height = 2 * py + font_size
    panel = Image.new("RGBA", (width * 2, height * 2))
    draw = ImageDraw.Draw(panel)
    draw.rounded_rectangle(
        (0, 0, width * 2 - 1, height * 2 - 1),
        radius=round(theme.radius * unit * 2),
        fill=(*ImageColor.getrgb(theme.panel), round(255 * theme.opacity)),
    )
    draw.text((2 * px, height), prefix, font=font, fill=theme.muted, anchor="lm")
    draw.line(
        (2 * split, 2 * py, 2 * split, 2 * (height - py)),
        fill=theme.divider,
        width=max(1, round(2 * unit)),
    )
    draw.text((2 * (split + px), height), label, font=font, fill=theme.primary, anchor="lm")
    dw, dh = (media.height, media.width) if media.rotation % 180 else (media.width, media.height)
    ratio = float(media.sample_aspect_ratio)
    if media.rotation % 180:
        ratio = 1 / ratio
    shrink = min(1.0, (dw - 2 * margin) * ratio / width, (dh - 2 * margin) / height)
    size = (max(2, round(width * shrink / ratio / 2) * 2), max(2, round(height * shrink / 2) * 2))
    return np.asarray(panel.resize(size, Image.Resampling.LANCZOS)), margin


def _plane(frame: av.VideoFrame, index: int) -> ImageArray:
    plane = frame.planes[index]
    # PyAV exports a writable buffer, omitted by its Python 3.11 stubs.
    data = np.frombuffer(plane, dtype=np.uint8)  # type: ignore[call-overload]
    return data.reshape(plane.height, plane.line_size)[:, : plane.width]


@dataclass
class Tag:
    segment: Segment
    rotation: int
    fade: int
    layers: list[tuple[int, int, ImageArray, NDArray[np.float32]]]

    @classmethod
    def make(
        cls,
        segment: Segment,
        media: Media,
        theme: DebugTheme,
        pixel_format: str,
        tracks: ShotTracks | None = None,
        status: str | None = None,
    ) -> "Tag":
        rgba, margin = _raster(segment, media, theme, tracks, status)
        tile = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgba[:, :, :3]), format="rgb24")
        tile = tile.reformat(format=pixel_format)
        alpha = rgba[:, :, 3].astype(np.float32) / 255
        dw, dh = (
            (media.height, media.width) if media.rotation % 180 else (media.width, media.height)
        )

        def position(corner: Corner) -> tuple[int, int]:
            left = margin if corner.endswith("left") else dw - margin - tile.width
            top = margin if corner.startswith("top") else dh - margin - tile.height
            return left, top

        def penalty(corner: Corner) -> float:
            left, top = position(corner)
            right, bottom = left + tile.width, top + tile.height
            cost = segment.evidence.corner_density[corner]
            for x, y, r, b in segment.graphics_px:
                if left < r and right > x and top < b and bottom > y:
                    cost += 1
            if tracks:
                hits = sum(
                    1
                    for t in tracks.tracks
                    for p in t.positions
                    for x, y, r, b in (p.box_px,)
                    if left < r and right > x and top < b and bottom > y
                )
                cost += hits / (segment.end_frame - segment.start_frame)
            return cost

        corner = (
            min(segment.evidence.corner_density, key=penalty) if tracks else segment.status_corner
        )
        left, top = position(corner)
        layers = []
        for channel in range(3):
            pixels = _plane(tile, channel).copy()
            h, w = pixels.shape
            factor = tile.width // w
            weights = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA)
            layers.append(
                (
                    max(0, left) // factor,
                    max(0, top) // factor,
                    pixels,
                    weights.astype(np.float32, copy=False),
                )
            )
        return cls(segment, media.rotation, theme.fade_frames, layers)

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        x, y, tile, _ = self.layers[0]
        return x, y, x + tile.shape[1], y + tile.shape[0]

    def paint(self, frame: av.VideoFrame, index: int, strength: float = 1.0) -> None:
        length = self.segment.end_frame - self.segment.start_frame
        distance = min(index - self.segment.start_frame + 1, self.segment.end_frame - index)
        opacity = min(strength, distance / min(self.fade, (length + 1) // 2))
        for channel, (x, y, pixels, weights) in enumerate(self.layers):
            plane = oriented(_plane(frame, channel), self.rotation)
            h, w = pixels.shape
            target = plane[y : y + h, x : x + w]
            a = weights * opacity
            target[:] = np.rint(target * (1 - a) + pixels * a).astype(np.uint8)
