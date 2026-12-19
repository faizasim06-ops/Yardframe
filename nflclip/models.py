"""Stage contracts. Frame ranges are zero-based and end-exclusive."""

from fractions import Fraction
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ClipError(Exception):
    """Actionable media, configuration or verification error."""


Score = Annotated[float, Field(ge=0, le=1)]
View = Literal["wide_game", "tight", "sideline", "crowd", "graphic", "replay", "unknown"]
Corner = Literal["top_left", "top_right", "bottom_left", "bottom_right"]


class Audio(Record):
    codec: str
    sample_rate: int
    channels: int
    layout: str | None
    language: str | None
    default: bool
    time_base: Fraction
    packets: int
    extradata_hash: str | None
    payload_sha256: str
    timeline_sha256: str


class Media(Record):
    width: int
    height: int
    codec: str
    pixel_format: str
    rotation: int
    sample_aspect_ratio: Fraction
    time_base: Fraction
    pts: tuple[int, ...]
    last_duration: int
    frame_count: int
    average_fps: Fraction
    nominal_fps: Fraction | None
    declared_average_fps: Fraction | None
    stream_duration: Fraction | None
    # Reuse a reordered packet clock only when a simple presentation clock loses metadata.
    decode_ticks: tuple[tuple[int, int], ...] | None
    variable_rate: bool
    video_duration: Fraction
    container_duration: Fraction | None
    audio: tuple[Audio, ...]

    @model_validator(mode="after")
    def validate_clock(self) -> Self:
        if not self.pts or len(self.pts) != self.frame_count or self.last_duration <= 0:
            raise ValueError("Invalid frame count or final frame interval")
        if self.decode_ticks is not None and len(self.decode_ticks) != self.frame_count:
            raise ValueError("Incomplete decode clock")
        if any(self.duration_at(i) <= 0 for i in range(self.frame_count)):
            raise ValueError("Invalid frame times")
        return self

    def duration_at(self, index: int) -> int:
        if index + 1 == self.frame_count:
            return self.last_duration
        return self.pts[index + 1] - self.pts[index]

    def seconds_at(self, index: int) -> float:
        if index == self.frame_count:
            return float(self.video_duration)
        return float((self.pts[index] - self.pts[0]) * self.time_base)


class Evidence(Record):
    turf_fraction: Score
    lined_frame_fraction: Score
    edge_fraction: Score
    flat_fraction: Score
    dark_fraction: Score
    center_color_fraction: Score | None = None
    longest_hold_seconds: float | None = None
    shared_lower_edge_fraction: Score | None = None
    missing_lower_edge_fraction: Score | None = None
    repeat_fraction: Score
    repeat_cycles: int
    corner_density: dict[Corner, float]


Box = tuple[float, float, float, float]


class Segment(Record):
    graphics_px: tuple[Box, ...] = ()
    index: int
    start_frame: int
    end_frame: int
    start_seconds: float
    end_seconds: float
    view: View
    confidence: Score
    boundary_score: Score | None
    playback: Literal["unknown", "possible_slow_motion", "possible_replay"]
    status_corner: Corner
    evidence: Evidence


class Analysis(Record):
    media: Media
    segments: tuple[Segment, ...]

    @model_validator(mode="after")
    def validate_segments(self) -> Self:
        start = 0
        for index, segment in enumerate(self.segments, 1):
            if segment.index != index or segment.start_frame != start or segment.end_frame <= start:
                raise ValueError("Segments must be contiguous and ordered")
            start = segment.end_frame
        if start != self.media.frame_count:
            raise ValueError("Segments do not cover the clip")
        return self


class Verification(Record):
    frames: int
    timestamps_equal: bool
    dimensions_equal: bool
    display_geometry_equal: bool
    video_duration_equal: bool
    container_duration_equal: bool | None
    average_rate_equal: bool
    declared_average_rate_equal: bool | None
    stream_duration_equal: bool | None
    nominal_rate_equal: bool | None
    audio_streams: int
    audio_payloads_equal: bool
    audio_timing_equal: bool
    audio_format_equal: bool


class Position(Record):
    # Yard coordinates only exist when a registration supports the observation.
    field_yd: tuple[float, float] | None = Field(default=None, exclude_if=lambda v: v is None)
    local_yd: tuple[float, float] | None = Field(default=None, exclude_if=lambda v: v is None)
    mapping_confidence: Score | None = Field(default=None, exclude_if=lambda v: v is None)
    frame: int
    box_px: Box
    foot_px: tuple[float, float]
    observed_box_px: Box | None
    detector_score: Score | None
    confidence: Score


class Track(Record):
    id: str
    segment: int
    kind: Literal["player", "referee", "unknown"]
    kind_confidence: Score
    team: Literal["A", "B"] | None
    team_confidence: Score | None
    positions: tuple[Position, ...]


class ShotTracks(Record):
    segment: int
    status: Literal["tracked", "no_tracks", "paused", "unavailable"]
    detector_frames: int = 0
    motion_estimates: int = 0
    identity_breaks: int = 0
    palette: dict[str, str] = {}
    tracks: tuple[Track, ...] = ()


class Tracking(Record):
    weights: str
    weights_sha256: str | None
    device: str | None
    stride: int
    input_size: int
    warning: str | None = None
    shots: tuple[ShotTracks, ...]


Triple = tuple[float, float, float]
Transform = tuple[Triple, Triple, Triple]


class FieldFrame(Record):
    frame: int
    source: Literal["landmarks", "motion", "screen"] = "screen"
    yard_to_pixel: Transform | None = None
    confidence: Score = 0
    nearest_landmarks: int | None = None
    fit_rmse_px: float | None = None
    hash_count: int = 0
    stripe_count: int = 0
    flow_inliers: int = 0
    paint_support: Score | None = None


class Formation(Record):
    scrimmage_x_yd: float
    line_confidence: Score
    direction: Literal["left", "right", "up", "down"] | None = None
    direction_x: Literal[-1, 1] | None = None
    offense: Literal["A", "B"] | None = None
    direction_confidence: Score | None = None
    sample_frames: tuple[int, ...]
    source: Literal["formation", "formation_and_paint"] = "formation"


class FieldShot(Record):
    segment: int
    reference: Literal["absolute", "relative", "screen", "paused"]
    view: Literal["sideline", "end_zone"] | None = None
    anchor_votes: int = 0
    anchor_agreement: Score | None = None
    anchor_source: Literal["numbers", "goal", "numbers_and_goal"] | None = None
    formation: Formation | None = None
    frames: tuple[FieldFrame, ...] = ()
    reason: str | None = None


class FieldAnalysis(Record):
    length_yd: float
    width_yd: float
    shots: tuple[FieldShot, ...]


class BallPosition(Record):
    frame: int
    center_px: tuple[float, float]
    diameter_px: float
    source: Literal["detector", "visual", "fit"]
    confidence: Score
    detector_score: Score | None = None
    phase: Literal["set", "snap", "held", "flight", "loose"]
    fit_error_px: float | None = None


class Possession(Record):
    frame: int
    track_id: str
    team: Literal["A", "B"] | None
    source: Literal["proximity", "inferred"]
    confidence: Score


class PlayEvent(Record):
    kind: Literal[
        "snap",
        "handoff",
        "release",
        "pitch",
        "catch",
        "incompletion",
        "fumble",
        "recovery",
        "tackle",
        "out_of_bounds",
        "touchdown",
        "end",
    ]
    frame: int
    seconds: float
    since_snap: float | None
    confidence: Score
    evidence: str
    inferred: bool
    track_id: str | None = None
    other_track_id: str | None = None


class Tackler(Record):
    track_id: str
    carrier_id: str
    start_frame: int
    end_frame: int
    contact_frames: tuple[int, ...]
    confidence: Score
    inferred: Literal[True] = True
    evidence: str


class BallShot(Record):
    primary_tackler: Tackler | None = None
    segment: int
    status: Literal["tracked", "partial", "unavailable", "paused"]
    positions: tuple[BallPosition, ...] = ()
    possession: tuple[Possession, ...] = ()
    events: tuple[PlayEvent, ...] = ()
    reason: str | None = None


class BallAnalysis(Record):
    weights: str | None
    weights_sha256: str | None
    warning: str | None = None
    shots: tuple[BallShot, ...]


class Measurement(Record):
    """Unit is part of the metric name. Flags and class labels also have confidence."""

    value: float | bool | str
    confidence: Score
    frame: int
    start_frame: int | None = None
    peer_id: str | None = None


class MotionSample(Record):
    frame: int
    speed_mph: float
    confidence: Score
    acceleration_yd_s2: float | None = None
    acceleration_confidence: Score | None = None


class PlayerMetrics(Record):
    track_id: str
    team: Literal["A", "B"] | None
    motion: tuple[MotionSample, ...]
    summary: dict[str, Measurement]
    # The same player can face several opponents over a play.
    matchups: dict[str, dict[str, Measurement]]


class MetricShot(Record):
    segment: int
    status: Literal["measured", "partial", "paused", "unavailable"]
    start_frame: int
    end_frame: int
    players: tuple[PlayerMetrics, ...] = ()
    summary: dict[str, Measurement] = Field(default_factory=dict)
    pocket_space_yd: tuple[Measurement, ...] = ()
    limitations: tuple[str, ...] = ()


class Metrics(Record):
    shots: tuple[MetricShot, ...]
    parameters: dict[str, float]


class Stance(Record):
    subject: str
    group: Literal["line", "backfield", "wide"]
    features: dict[str, Measurement]
    pose_frames: tuple[int, ...]


class Cue(Record):
    name: str
    reason: str
    contribution: float


class Forecast(Record):
    start_frame: int
    frozen_frame: int
    play: Literal["run", "pass"] | None
    side: Literal["left", "right"] | None
    confidence: Score
    side_confidence: Score | None
    margin: float
    side_margin: float
    cues: tuple[Cue, ...]
    side_evidence: tuple[str, ...]
    stances: tuple[Stance, ...]


class Comparison(Record):
    play: Literal["run", "pass"] | None
    side: Literal["left", "right"] | None
    frame: int
    confidence: Score
    play_match: bool | None
    side_match: bool | None


class Look(Record):
    frame: int
    shoulder_deg: float
    head_deg: float | None
    bearing_deg: float
    confidence: Score
    target_id: str | None = None
    read_index: int | None = None


class ReadInterval(Record):
    target_id: str
    first: int
    last: int
    confidence: Score


class FacingInterval(Record):
    zone: Literal["left", "middle", "right", "backfield"]
    first: int
    last: int
    confidence: Score


class QBWindow(Record):
    track_id: str
    source: Literal["release", "handoff", "snap", "dropback"]
    start_s: float
    end_s: float


class ReadShot(Record):
    segment: int
    forecast: Forecast | None = None
    observed: Comparison | None = None
    passer_id: str | None = None
    qb_window: QBWindow | None = None
    looks: tuple[Look, ...] = ()
    intervals: tuple[ReadInterval, ...] = ()
    facing: tuple[FacingInterval, ...] = ()
    read_count: Measurement | None = None
    threw_to_first_read: Measurement | None = None
    time_to_throw_s: Measurement | None = None
    time_in_pocket_s: Measurement | None = None
    limitations: tuple[str, ...] = ()


class ReadAnalysis(Record):
    weights_sha256: str | None
    warning: str | None = None
    shots: tuple[ReadShot, ...]


class GradeComponent(Record):
    metric: str
    label: str
    unit: str
    measurement: Measurement
    zero: float
    full: float
    configured_weight: float
    effective_weight: Score
    normalized: float
    points: float


class Grade(Record):
    track_id: str
    role: str
    score: int = Field(ge=0, le=100)
    confidence: Score
    low_confidence: bool
    coverage: Score
    components: tuple[GradeComponent, ...]
    missing: tuple[str, ...]


class GradeShot(Record):
    segment: int
    grades: tuple[Grade, ...] = ()
    limitations: tuple[str, ...] = ()


class Grades(Record):
    shots: tuple[GradeShot, ...]
    parameters: dict[str, object]
    summary_segment: int | None


class Report(Record):
    roster: dict[str, str] = Field(default_factory=dict)
    yards_to_go: dict[int, float] = Field(default_factory=dict)
    grades: Grades | None = None
    summary_file: str | None = None
    summary_segment: int | None = None
    reads: ReadAnalysis | None = None
    metrics: Metrics | None = None
    ball: BallAnalysis | None = None
    field: FieldAnalysis | None = None
    tracking: Tracking | None = None
    schema_version: Literal[
        "1.0", "2.0", "3.0", "4.0", "5.0", "6.0", "7.0", "8.0", "9.0", "10.0"
    ] = "10.0"
    milestone: Literal[1, 2, 3, 4, 5, 6, 7, 8] = 8
    source_sha256: str
    output_file: str
    warning: str | None
    mode: Literal["fast", "quality"]
    debug_overlay: bool
    analysis: Analysis
    output: Media
    verification: Verification
