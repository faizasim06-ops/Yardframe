"""Use libavcodec for timestamped video frames and FFmpeg stream copy for original audio."""

from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import av

from ..frames import Progress, frames
from ..models import (
    Analysis,
    BallAnalysis,
    Box,
    ClipError,
    FieldAnalysis,
    Grades,
    Media,
    Metrics,
    ReadAnalysis,
    Tracking,
)
from ..render.debug import Tag
from ..render.field import FieldLayer, _blend
from ..render.markers import Markers
from ..render.play import PlayLayer
from ..render.reads import ReadsLayer, read_anchor
from ..settings import (
    CardTheme,
    DebugTheme,
    Encoding,
    FieldTheme,
    MarkerTheme,
    PlayTheme,
    ReadSettings,
    ReadTheme,
)
from ..utils import run


def encode(
    path: Path,
    video: Path,
    analysis: Analysis,
    settings: Encoding,
    theme: DebugTheme,
    progress: Progress,
    tracking: Tracking | None = None,
    markers: MarkerTheme | None = None,
    field: FieldAnalysis | None = None,
    field_theme: FieldTheme | None = None,
    ball: BallAnalysis | None = None,
    play_theme: PlayTheme | None = None,
    reads: ReadAnalysis | None = None,
    read_cfg: ReadSettings | None = None,
    read_theme: ReadTheme | None = None,
    grades: Grades | None = None,
    card_theme: CardTheme | None = None,
    metrics: Metrics | None = None,
    roster: dict[str, str] | None = None,
    yards_to_go: dict[int, float] | None = None,
) -> None:
    source = analysis.media
    # 4:2:0 requires even dimensions. Preserve odd geometry via 4:4:4, never resize or pad.
    fmt = "yuv444p" if (source.width % 2 or source.height % 2) else "yuv420p"
    timescale = source.time_base.denominator
    base = Fraction(1, timescale)
    durations = {
        pts * source.time_base.numerator: source.duration_at(i) * source.time_base.numerator
        for i, pts in enumerate(source.pts)
    }
    opts = {"video_track_timescale": str(timescale), "movie_timescale": str(timescale)}
    with av.open(str(video), mode="w", options=opts) as writer:
        stream = writer.add_stream("libx264", rate=source.average_fps)
        stream.width, stream.height = source.width, source.height
        stream.pix_fmt = fmt
        stream.time_base = base
        codec = stream.codec_context
        codec.time_base = base
        codec.sample_aspect_ratio = source.sample_aspect_ratio
        # Emit packets in presentation order, with independent DTS where the source needs it.
        codec.max_b_frames = 0
        stream.options = {"crf": str(settings.crf), "preset": settings.preset}

        clock = iter(source.decode_ticks) if source.decode_ticks else None

        def mux(frame: av.VideoFrame | None) -> None:
            for packet in stream.encode(frame):
                if packet.pts not in durations or packet.time_base != base:
                    raise ClipError(
                        "H.264 encoder changed the source time base or presentation time."
                    )
                packet.duration = durations.pop(packet.pts)
                if clock is not None:
                    dts, duration = next(clock)
                    packet.dts = dts * source.time_base.numerator
                    packet.duration = duration * source.time_base.numerator
                writer.mux(packet)

        anchor = (
            read_anchor(analysis, tracking, reads, source, theme, read_theme)
            if tracking
            and reads
            and read_theme
            and (read_theme.pre_snap or read_theme.read_counter)
            else None
        )
        shots = iter(analysis.segments)
        shot = next(shots)
        tag = None
        rings = None
        overlay = None
        pose_only = None
        play = None
        for i, frame in frames(path, source):
            if i == shot.end_frame:
                shot = next(shots)
                tag = None
            if i == 0:
                codec.colorspace = frame.colorspace
                codec.color_range = frame.color_range
            output = frame.reformat(format=fmt)
            if i == shot.start_frame and min(source.width, source.height) >= 2:
                tracks = tracking.shots[shot.index - 1] if tracking else None
                if theme.enabled:
                    tag = Tag.make(shot, source, theme, fmt, tracks)
                section = field.shots[shot.index - 1] if field else None
                overlay = None
                pose_only = None
                play = None
                if ball and play_theme and tracks:
                    play = PlayLayer(
                        shot,
                        tracks,
                        ball.shots[shot.index - 1],
                        source,
                        play_theme,
                        theme,
                        fmt,
                        tag,
                    )
                carriers = play.carriers if play else None
                accent = play_theme.accent if play_theme else "#ffcf70"
                if shot.playback == "possible_slow_motion":
                    if theme.enabled:
                        tag = Tag.make(
                            shot, source, theme, fmt, tracks, "Speed uncertain  /  Timing paused"
                        )
                    if section and tracks and reads and read_cfg and read_theme and ball:
                        bodies = defaultdict(list)
                        for tr in tracks.tracks:
                            for p in tr.positions:
                                bodies[p.frame].append(p.box_px)
                        bounds: dict[int, list[Box]] = defaultdict(list)
                        if tag:
                            for j in range(shot.start_frame, shot.end_frame):
                                bounds[j].append(tag.bounds)
                        size = (
                            (source.height, source.width)
                            if source.rotation % 180
                            else (source.width, source.height)
                        )
                        pose_only = ReadsLayer(
                            shot,
                            tracks,
                            section,
                            source,
                            theme,
                            fmt,
                            size,
                            bounds,
                            bodies,
                            reads.shots[shot.index - 1],
                            read_cfg,
                            read_theme,
                            ball.shots[shot.index - 1],
                            _blend,
                            anchor,
                        )
                elif section and section.view and tracks and field_theme and markers:
                    overlay = FieldLayer(
                        shot,
                        tracks,
                        section,
                        source,
                        field_theme,
                        theme,
                        markers,
                        fmt,
                        tag,
                        carriers,
                        accent,
                        play.timeline if play else None,
                        play.points if play and play.cfg.ball_marker else None,
                        play.tackler if play else None,
                        reads.shots[shot.index - 1] if reads else None,
                        read_cfg,
                        read_theme,
                        ball.shots[shot.index - 1] if ball else None,
                        grades.shots[shot.index - 1] if grades else None,
                        card_theme,
                        anchor,
                        metrics.shots[shot.index - 1] if metrics else None,
                        roster,
                        (yards_to_go or {}).get(shot.index),
                    )
                rings = (
                    Markers(
                        shot,
                        tracks,
                        source,
                        markers,
                        theme,
                        fmt,
                        None if overlay else tag,
                        overlay.bounds if overlay else None,
                        section,
                        carriers,
                        accent,
                    )
                    if tracks
                    and markers
                    and tracks.tracks
                    and shot.playback != "possible_slow_motion"
                    else None
                )
            if tag or rings or overlay or play or pose_only:
                output.make_writable()
                if pose_only:
                    pose_only.paint(output, i)
                if overlay:
                    overlay.paint(output, i)
                    if overlay.read_layer:
                        overlay.read_layer.paint(output, i)
                if rings:
                    rings.paint(output, i)
                if play:
                    play.paint(output, i)
                if tag and not overlay:
                    tag.paint(output, i)
            output.pts = source.pts[i] * source.time_base.numerator
            output.time_base = base
            output.pict_type = 0
            mux(output)
            progress("Render", i + 1, source.frame_count)
        mux(None)
        if durations:
            raise ClipError("The encoder did not emit every source frame.")


def _matroska_options(media: Media) -> list[str]:
    """Preserve declared timing when moving a WebM clock through the H.264 intermediate."""
    options: list[str] = []
    if media.nominal_fps and media.nominal_fps == media.declared_average_fps:
        # With stream copy, -r only signals DefaultDuration. Millisecond timestamps
        # can round alternating video intervals without changing the declared rate.
        options.extend(["-r:v:0", str(media.nominal_fps)])
    if media.container_duration is None:
        return options
    for index, audio in enumerate(media.audio):
        if audio.codec != "vorbis" or not audio.packets:
            continue
        # A Vorbis block can extend past the WebM presentation end. Limit the
        # final block's muxing span only. The payload and its PTS stay untouched.
        # Verification re-reads every packet's decoded duration and trim flags.
        end = media.container_duration / audio.time_base
        if end.denominator == 1:
            # Matroska counts a negative encoder pre-roll in its container duration.
            stop = f"({end}+min(STARTPTS,0))"
            duration = (
                f"if(eq(N,{audio.packets - 1})*lt(PTS,{stop}),min(DURATION,{stop}-PTS),DURATION)"
            )
            options.extend([f"-bsf:a:{index}", f"setts=duration='{duration}'"])
    return options


def remux(path: Path, video: Path, output: Path, media: Media) -> None:
    """Keep original offsets, every audio track and the display matrix angle."""
    mux_options = (
        _matroska_options(media)
        if output.suffix.lower() == ".mkv"
        else ["-video_track_timescale", str(media.time_base.denominator), "-movflags", "+faststart"]
    )
    run(
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-copyts",
        "-display_rotation:v:0",
        str(media.rotation),
        "-i",
        str(video),
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
        "-map_metadata",
        "1",
        "-map_chapters",
        "-1",
        "-c",
        "copy",
        "-avoid_negative_ts",
        "disabled",
        *mux_options,
        str(output),
    )
