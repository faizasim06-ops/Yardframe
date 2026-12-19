"""Strict checks. Never publish a file when one of these invariants fails."""

from ..models import ClipError, Media, Verification


def verify(source: Media, result: Media) -> Verification:
    if source.frame_count != result.frame_count:
        raise ClipError(f"Frame count changed from {source.frame_count} to {result.frame_count}.")
    for i, (a, b) in enumerate(zip(source.pts, result.pts, strict=True)):
        if a * source.time_base != b * result.time_base:
            raise ClipError(
                f"Timestamp changed at frame {i}: "
                f"{a * source.time_base} to {b * result.time_base} seconds."
            )
    if len(source.audio) != len(result.audio):
        raise ClipError("Audio stream count changed during export.")
    audio = tuple(zip(source.audio, result.audio, strict=True))
    checks = Verification(
        frames=source.frame_count,
        timestamps_equal=True,
        dimensions_equal=(source.width, source.height) == (result.width, result.height),
        display_geometry_equal=(source.rotation, source.sample_aspect_ratio)
        == (result.rotation, result.sample_aspect_ratio),
        video_duration_equal=source.video_duration == result.video_duration,
        container_duration_equal=(
            source.container_duration == result.container_duration
            if source.container_duration is not None
            else None
        ),
        average_rate_equal=source.average_fps == result.average_fps,
        declared_average_rate_equal=(
            source.declared_average_fps == result.declared_average_fps
            if source.declared_average_fps is not None
            else None
        ),
        stream_duration_equal=(
            source.stream_duration == result.stream_duration
            if source.stream_duration is not None
            else None
        ),
        nominal_rate_equal=(
            source.nominal_fps == result.nominal_fps if source.nominal_fps is not None else None
        ),
        audio_streams=len(audio),
        audio_payloads_equal=all(
            (a.packets, a.payload_sha256) == (b.packets, b.payload_sha256) for a, b in audio
        ),
        audio_timing_equal=all(a.timeline_sha256 == b.timeline_sha256 for a, b in audio),
        audio_format_equal=all(
            (
                a.codec,
                a.channels,
                a.layout,
                a.sample_rate,
                a.extradata_hash,
                a.language or "und",
                a.default,
            )
            == (
                b.codec,
                b.channels,
                b.layout,
                b.sample_rate,
                b.extradata_hash,
                b.language or "und",
                b.default,
            )
            for a, b in audio
        ),
    )
    failures = [key for key, value in checks.model_dump().items() if value is False]
    if failures:
        raise ClipError(
            f"Round-trip mismatch: {', '.join(failures)}. "
            f"Video durations {source.video_duration} → {result.video_duration} s, "
            f"container durations {source.container_duration} → "
            f"{result.container_duration} s. Original audio was not transcoded."
        )
    return checks
