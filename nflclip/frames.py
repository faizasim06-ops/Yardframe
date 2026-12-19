"""Shared decode and display conventions for analysis and rendering."""

from collections.abc import Callable, Iterator
from pathlib import Path

import av
import numpy as np
from av.stream import Disposition
from numpy.typing import NDArray

from .models import ClipError, Media

ImageArray = NDArray[np.uint8]
Progress = Callable[[str, int, int], None]


def frames(path: Path, media: Media) -> Iterator[tuple[int, av.VideoFrame]]:
    with av.open(str(path)) as reader:
        stream = next(
            v for v in reader.streams.video if not v.disposition & Disposition.attached_pic
        )
        count = 0
        for index, frame in enumerate(reader.decode(stream)):
            if (
                index >= media.frame_count
                or frame.pts is None
                or frame.time_base is None
                or frame.pts * frame.time_base != media.pts[index] * media.time_base
            ):
                raise ClipError(f"Decoder disagrees with ffprobe at frame {index}.")
            count += 1
            yield index, frame
        if count != media.frame_count:
            raise ClipError(f"Decoder produced {count} of {media.frame_count} frames.")


def oriented(array: ImageArray, rotation: int) -> ImageArray:
    """FFprobe display matrices report positive counterclockwise rotation."""
    return np.rot90(array, (rotation // 90) % 4)
