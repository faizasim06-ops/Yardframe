"""Measure decoded presentation times and fingerprint every encoded audio stream."""

import hashlib
import json
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from typing import Any

from ..models import Audio, ClipError, Media
from ..utils import run


def _ratio(value: str | None) -> Fraction | None:
    if value in (None, "N/A", "0/0", "0:1", "0/1"):
        return None
    return Fraction(str(value).replace(":", "/"))


def _audio(path: Path, streams: list[dict[str, Any]]) -> tuple[Audio, ...]:
    if not streams:
        return ()
    # Hash packet boundaries too. Canonical rational times allow lossless timescale changes.
    packets = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_packets",
            "-show_data_hash",
            "sha256",
            "-show_entries",
            "packet=stream_index,pts,duration,data_hash:packet_side_data=skip_samples,discard_padding",
            "-of",
            "json",
            str(path),
        )
    ).get("packets", [])
    result = []
    for stream in streams:
        payload = hashlib.sha256()
        timing = hashlib.sha256()
        base = Fraction(stream["time_base"])
        count = 0
        for packet in packets:
            if packet["stream_index"] != stream["index"]:
                continue
            count += 1
            payload.update(packet["data_hash"].encode())
            times = tuple(
                str(packet[k] * base) if k in packet else None for k in ("pts", "duration")
            )
            trim = [
                (x.get("skip_samples", 0), x.get("discard_padding", 0))
                for x in packet.get("side_data_list", [])
            ]
            timing.update(json.dumps([times, trim]).encode())
        result.append(
            Audio(
                codec=stream["codec_name"],
                sample_rate=int(stream["sample_rate"]),
                channels=stream["channels"],
                layout=stream.get("channel_layout"),
                language=stream.get("tags", {}).get("language"),
                default=bool(stream.get("disposition", {}).get("default")),
                time_base=base,
                packets=count,
                extradata_hash=stream.get("extradata_hash"),
                payload_sha256=payload.hexdigest(),
                timeline_sha256=timing.hexdigest(),
            )
        )
    return tuple(result)


def _decode_ticks(
    path: Path, stream: int, pts: tuple[int, ...]
) -> tuple[tuple[int, int], ...] | None:
    """Retain packet spacing when the track's decode and presentation clocks differ.

    A B-frame source can have a different first/last DTS gap than the corresponding
    PTS gap. The MP4 sample table uses the former for the advertised average rate.
    Reuse that clock only when valid for the new presentation-ordered packets.
    """
    packets = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            str(stream),
            "-show_packets",
            "-show_entries",
            "packet=dts,duration",
            "-of",
            "json",
            str(path),
        )
    ).get("packets", [])
    if len(packets) != len(pts) or any("dts" not in p or not p.get("duration") for p in packets):
        return None
    ticks = tuple((int(p["dts"]), int(p["duration"])) for p in packets)
    if any(t[0] > p for t, p in zip(ticks, pts, strict=True)):
        return None
    if any(a[0] >= b[0] for a, b in pairwise(ticks)):
        return None
    return ticks


def probe(path: Path) -> Media:
    """Use actual frame PTS, never the container's advertised frame count or float fps."""
    path = path.resolve()
    info = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-show_data_hash",
            "sha256",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        )
    )
    streams = info.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise ClipError(f"No playable video stream in {path.name}.")
    frames = json.loads(
        run(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            str(video["index"]),
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp,duration,pkt_duration",
            "-of",
            "json",
            str(path),
        )
    ).get("frames", [])
    if not frames or any("best_effort_timestamp" not in f for f in frames):
        raise ClipError("No complete decoded video timeline. Check for damaged or missing frames.")
    pts = tuple(int(f["best_effort_timestamp"]) for f in frames)
    steps = [b - a for a, b in pairwise(pts)]
    if steps and min(steps) <= 0:
        raise ClipError("Non-increasing presentation times cannot be preserved in H.264/MP4.")
    base = Fraction(video["time_base"])
    nominal = _ratio(video.get("r_frame_rate"))
    last = frames[-1]
    tail = int(last.get("duration") or last.get("pkt_duration") or 0)
    stream_duration = None
    if video.get("duration_ts") is not None:
        stream_duration = int(video["duration_ts"]) * base
        stream_end = int(video.get("start_pts", pts[0])) + int(video["duration_ts"])
        if stream_end > pts[-1]:
            tail = stream_end - pts[-1]
    if tail <= 0:
        raise ClipError("The last frame has no trustworthy duration.")
    duration = (pts[-1] - pts[0] + tail) * base
    declared_rate = _ratio(video.get("avg_frame_rate"))
    ticks = None
    if stream_duration is not None and (
        stream_duration != duration or (declared_rate and declared_rate != len(pts) / duration)
    ):
        ticks = _decode_ticks(path, video["index"], pts)
    rotation = next(
        (int(d["rotation"]) for d in video.get("side_data_list", []) if "rotation" in d),
        int(video.get("tags", {}).get("rotate", 0)),
    )
    # Coarse time bases such as WebM milliseconds alternate by one tick even at constant fps.
    variable = bool(steps and max(steps) - min(steps) > 1)
    return Media(
        width=video["width"],
        height=video["height"],
        codec=video["codec_name"],
        pixel_format=video.get("pix_fmt", "unknown"),
        rotation=rotation % 360,
        sample_aspect_ratio=_ratio(video.get("sample_aspect_ratio")) or Fraction(1),
        time_base=base,
        pts=pts,
        last_duration=tail,
        frame_count=len(pts),
        average_fps=len(pts) / duration,
        nominal_fps=nominal,
        declared_average_fps=declared_rate,
        stream_duration=stream_duration,
        decode_ticks=ticks,
        variable_rate=variable,
        video_duration=duration,
        container_duration=_ratio(info["format"].get("duration")),
        audio=_audio(path, [s for s in streams if s["codec_type"] == "audio"]),
    )
