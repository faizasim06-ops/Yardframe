"""Validated configuration shipped with both the source tree and installed wheel."""

import math
from pathlib import Path
from typing import Annotated, Self

import yaml
from pydantic import Field, PositiveFloat, PositiveInt, model_validator

from .models import Record, Score

PACKAGE = Path(__file__).parent
DEFAULT_CONFIG = PACKAGE / "config"


class SceneSettings(Record):
    thumbnail_width: PositiveInt
    max_thumbnail_height: PositiveInt
    histogram_bins: PositiveInt
    cut_histogram: Score
    cut_difference: Score
    cut_motion_ratio: Annotated[float, Field(ge=1)]
    strong_difference: Score
    min_shot_seconds: float
    turf_min_hsv: tuple[int, int, int]
    turf_max_hsv: tuple[int, int, int]
    paint_turf_radius: Score
    line_min_value: int
    line_max_saturation: int
    min_line_height: Score
    max_line_gap: Score
    parallel_tolerance_deg: float
    line_spacing: Score
    wide_turf: Score
    wide_lined_frames: Score
    tight_turf: Score
    center_fraction: Score
    color_min_saturation: Annotated[int, Field(ge=0, le=255)]
    color_hue_bins: Annotated[int, Field(ge=2, le=180)]
    tight_min_color: Score
    tight_min_edges: Score
    sideline_turf: Score
    crowd_max_turf: Score
    crowd_edges: Score
    graphic_min_flat: Score
    graphic_max_turf: Score
    dark_luma: Annotated[int, Field(ge=0, le=255)]
    graphic_max_dark: Score
    edge_low: int
    edge_high: int
    flat_gradient: int
    corner_width: Score
    corner_height: Score
    repeat_difference: Score
    repeat_fraction: Score
    repeat_cycles: PositiveInt
    min_repeat_cycle_fraction: Score
    replay_hold_seconds: Annotated[float, Field(gt=0)]
    lower_band_height: Score
    persistent_edge_fraction: Score
    replay_min_shared_edges: Score
    replay_min_missing_fraction: Score
    graphics_min_width: Score
    graphics_density: Score
    strong_cap: Score
    weak_cap: Score


class Encoding(Record):
    crf: Annotated[int, Field(ge=0, le=51)]
    preset: str


class Encoders(Record):
    fast: Encoding
    quality: Encoding


class DebugTheme(Record):
    enabled: bool
    reference: PositiveInt
    margin: PositiveInt
    font_size: PositiveInt
    minimum_font_size: PositiveInt
    padding_x: PositiveInt
    padding_y: PositiveInt
    radius: int = Field(ge=0)
    opacity: Score
    panel: str
    primary: str
    muted: str
    divider: str
    fade_frames: PositiveInt


class Detector(Record):
    weights: Path
    size: PositiveInt
    stride: PositiveInt


class DetectionSettings(Record):
    fast: Detector
    quality: Detector
    low_score: Score


class TrackingSettings(Record):
    work_size: PositiveInt
    min_height: Score
    max_height: Score
    max_aspect: float
    min_turf: Score
    sideline_width: Score
    corners: PositiveInt
    corner_quality: Score
    corner_spacing: PositiveInt
    ransac_pixels: float
    min_inliers: PositiveInt
    min_support: Score
    max_scale_change: Score
    max_pan: Score
    high_score: Score
    birth_score: Score
    confirmation: PositiveInt
    max_lost_seconds: float
    max_fill_seconds: float
    max_match_cost: Score
    max_weak_cost: Score
    max_center_shift: float
    appearance_weight: Score
    position_weight: Score
    velocity_gain: Score
    overlap_limit: Score
    smooth_seconds: float
    min_cluster_distance: float
    team_margin: Score
    stripe_threshold: Score
    stripe_fraction: Score
    max_pants_lightness: float
    max_official_chroma: float
    max_pants_chroma: float
    max_official_aspect: float
    color_weights: tuple[float, float, float, float, float, float, float, float, float]
    team_conflict_cost: Score
    identity_window: PositiveInt
    identity_margin: Score
    signature_scale: Annotated[tuple[PositiveFloat, ...], Field(min_length=9, max_length=9)]
    memory_samples: PositiveInt
    max_appearance_cost: Score
    min_recovery_overlap: Score
    age_penalty: Score
    min_paint_area: Score
    min_boundary_thickness: Score
    outside_turf: Score
    min_turf_difference: Score
    support_pad: Score

    @model_validator(mode="after")
    def check_tracking(self) -> Self:
        if self.position_weight + self.appearance_weight > 1 or self.high_score <= 0:
            raise ValueError("Invalid matching weights or high score")
        if not 0 < self.max_fill_seconds <= self.max_lost_seconds or self.max_center_shift <= 0:
            raise ValueError("Invalid motion gating or interpolation interval")
        if min(self.color_weights) <= 0 or self.min_cluster_distance <= 0:
            raise ValueError("Expected positive color weights and cluster distance")
        return self


class MarkerTheme(Record):
    players: bool
    referees: bool
    track_ids: bool
    opacity: Score
    fade_frames: PositiveInt
    radius_fraction: Score
    field_radius_yd: PositiveFloat
    min_radius: PositiveInt
    max_radius: PositiveInt
    aspect: Score
    stroke: float
    outline: float
    official_color: str
    outline_color: str
    label_size: PositiveInt
    show_threshold: Score


class FieldSettings(Record):
    work_size: PositiveInt
    sample_interval: PositiveInt
    paint_min: PositiveInt
    paint_max_saturation: PositiveInt
    paint_contrast: PositiveInt
    hough_votes: PositiveInt
    min_stripe: PositiveInt
    max_stripe_gap: PositiveInt
    max_slope: PositiveFloat
    row_tolerance: PositiveFloat
    min_row_marks: PositiveInt
    min_marks: PositiveInt
    min_span: PositiveFloat
    min_spacing: PositiveFloat
    max_spacing: PositiveFloat
    max_error: PositiveFloat
    quality_weights: tuple[Score, Score, Score, Score]
    full_span: PositiveFloat
    full_marks: PositiveInt
    full_stripes: PositiveInt
    min_key_paint: Score
    min_flow_paint: Score
    full_paint: Score
    min_anchor_agreement: Score
    max_drift_yd: PositiveFloat
    blend_window_seconds: PositiveFloat
    blend_sigma_seconds: PositiveFloat
    flow_decay: Score
    min_run_seconds: PositiveFloat
    min_quality: Score
    max_flow_seconds: PositiveFloat
    min_flow_points: PositiveInt
    flow_error: PositiveFloat
    flow_features: PositiveInt
    max_flow_change: Score
    alignment_seconds: PositiveFloat
    min_team: int = Field(ge=2)
    line_tolerance: PositiveFloat
    max_line_gap: PositiveFloat
    min_direction_margin: PositiveFloat
    min_front_separation: PositiveFloat
    min_purity: Score
    min_alignment_samples: int = Field(ge=3)
    stable_line_yd: PositiveFloat
    min_consensus: Score
    max_line_confidence: Score
    min_foot_score: Score
    paint_confirm_frames: int = Field(ge=3)
    paint_confirm_spread_yd: PositiveFloat

    @model_validator(mode="after")
    def check_geometry(self) -> Self:
        if not 0 < self.min_flow_paint <= self.min_key_paint <= self.full_paint:
            raise ValueError("Field paint thresholds must be positive and ordered")
        if self.min_spacing >= self.max_spacing or self.min_front_separation >= self.max_line_gap:
            raise ValueError("Field calibration ranges must be ordered")
        if abs(sum(self.quality_weights) - 1) > 1e-6:
            raise ValueError("Field quality weights must sum to one")
        return self


class FieldTheme(Record):
    first_down: bool = True
    first_down_color: str = "#ffcf70"
    pocket: bool = True
    pocket_max_yd: PositiveFloat = 5.0
    pocket_opacity: Score = 0.32
    pressure_timer: bool = True
    pressure_color: str = "#ff9985"
    separation: bool = True
    gap_color: str = "#bce5fa"
    gap_seconds: PositiveFloat = 0.55
    key_players: bool = True
    live_label_size: PositiveInt = 20
    live_min_confidence: Score = 0.28
    yard_lines: bool
    scrimmage: bool
    direction: bool
    minimap: bool
    guide_color: str
    guide_opacity: Score
    scrimmage_color: str
    line_opacity: Score
    line_width: PositiveFloat
    map_width: PositiveInt
    map_span_yd: int = Field(ge=20, le=120)
    endzone_span_yd: int = Field(ge=20, le=120)
    guide_label_size: PositiveInt
    guide_label_position: Score
    map_opacity: Score
    grass: str
    end_zone: str
    map_lines: str
    map_dots: PositiveInt
    map_role_radius: PositiveInt
    map_tackler_color: str
    primary_tackler: bool
    map_smooth_seconds: PositiveFloat
    map_outlier_yd: PositiveFloat
    map_duplicate_yd: PositiveFloat
    map_padding_yd: PositiveFloat
    map_min_span_yd: PositiveFloat
    fade_frames: PositiveInt


class FlightSearch(Record):
    max_height_fraction: Score
    lag_s: PositiveFloat
    contrast: int = Field(ge=1, le=255)
    turf_margin: PositiveFloat
    max_spread: PositiveFloat
    candidates: PositiveInt
    min_samples: int = Field(ge=7)
    min_duration_s: PositiveFloat
    min_coverage: Score
    max_break_s: PositiveFloat
    min_speed: PositiveFloat
    max_speed: PositiveFloat
    tolerance: Score
    launch_window_s: PositiveFloat
    support_window_s: PositiveFloat
    search_s: PositiveFloat


class BallSettings(Record):
    wide_flight: FlightSearch
    weights: Path
    fast_size: PositiveInt
    quality_size: PositiveInt
    candidate_score: Score
    motion_size: PositiveInt
    min_diameter: Score
    max_diameter: Score
    line_band_yd: PositiveFloat
    surge_seconds: PositiveFloat
    surge_speed_yd_s: PositiveFloat
    min_surge_players: PositiveInt
    set_tolerance_yd: PositiveFloat
    set_score: Score
    set_cluster_diameters: PositiveFloat
    set_min_samples: PositiveInt
    set_min_seconds: PositiveFloat
    set_foot_fraction: Score
    set_max_age_s: PositiveFloat
    launch_lead: Score
    held_max_shift: Score
    held_reach: Score
    min_arc_score: Score
    min_detector_support: int = Field(ge=1)
    anchor_score: Score
    catch_reach: PositiveFloat
    carry_limit_seconds: PositiveFloat
    min_flight_seconds: PositiveFloat
    min_flight_samples: int = Field(ge=4)
    gap_seconds: PositiveFloat
    max_flight_seconds: PositiveFloat
    fit_tolerance: PositiveFloat
    min_travel_diameters: PositiveFloat
    possession_gap: PositiveFloat
    handoff_radius_yd: PositiveFloat
    tackle_window_s: PositiveFloat
    tackle_highlight_s: PositiveFloat
    tackle_near_heights: PositiveFloat
    tackle_near_yd: PositiveFloat
    tackle_recent_s: PositiveFloat
    tackle_min_lead: Score
    min_contact_seconds: PositiveFloat
    max_play_seconds: PositiveFloat


class PlayTheme(Record):
    ball_marker: bool
    ball_trail: bool
    possession: bool
    timeline: bool
    accent: str
    radius: PositiveInt
    stroke: PositiveFloat
    trail_seconds: PositiveFloat
    timeline_width: PositiveInt
    timeline_height: PositiveInt
    label_size: PositiveInt
    fade_frames: PositiveInt


class MetricSettings(Record):
    min_confidence: Score
    min_team_confidence: Score
    max_frame_gap_s: PositiveFloat
    velocity_half_window_s: PositiveFloat
    min_fit_span_s: PositiveFloat
    min_motion_s: PositiveFloat
    acceleration_baseline_s: PositiveFloat
    max_speed_yd_s: PositiveFloat
    max_acceleration_yd_s2: PositiveFloat
    max_fit_error_yd: PositiveFloat
    max_step_error_yd: PositiveFloat
    peak_support_s: PositiveFloat
    stationary_yd_s: PositiveFloat
    pressure_radius_yd: PositiveFloat
    sustain_s: PositiveFloat
    line_depth_yd: PositiveFloat
    line_half_width_yd: PositiveFloat
    engagement_yd: PositiveFloat
    beat_margin_yd: PositiveFloat
    win_window_s: PositiveFloat
    advance_window_s: PositiveFloat = 0.6
    contact_yd: PositiveFloat
    escaped_yd: PositiveFloat
    miss_followup_s: PositiveFloat
    pursuit_s: PositiveFloat
    pursuit_radius_yd: PositiveFloat
    min_defenders: PositiveInt
    lane_half_width_yd: PositiveFloat
    lane_lookahead_yd: PositiveFloat
    base_gain_yd: PositiveFloat
    blocker_credit_yd: PositiveFloat
    free_defender_cost_yd: PositiveFloat
    route_span_s: PositiveFloat
    min_route_s: PositiveFloat
    min_route_yd: PositiveFloat
    route_speed_yd_s: PositiveFloat
    route_break_deg: PositiveFloat
    route_cross_deg: PositiveFloat
    route_return_deg: PositiveFloat
    vertical_depth_yd: PositiveFloat
    short_break_yd: PositiveFloat

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if not self.route_break_deg < self.route_cross_deg < self.route_return_deg < 180:
            raise ValueError("Route angles must increase below 180 degrees")
        if (
            self.contact_yd >= self.escaped_yd
            or self.min_fit_span_s > 2 * self.velocity_half_window_s
        ):
            raise ValueError("Incompatible measurement windows or contact radii")
        return self


class ReadSettings(Record):
    weights: Path
    size: PositiveInt
    deep_back_yd: PositiveFloat
    line_tolerance_yd: PositiveFloat
    gap_difference_yd: PositiveFloat
    gap_offset_yd: PositiveFloat
    head_weight: Score
    axis_min_ratio: Score
    min_peer_score: Score
    min_mapping_score: Score
    pre_seconds: PositiveFloat
    freeze_seconds: PositiveFloat
    min_window: PositiveFloat
    grid_interval: PositiveInt
    pose_hz: PositiveFloat
    qb_hz: PositiveFloat
    qb_window_s: PositiveFloat
    qb_snap_s: PositiveFloat
    qb_retreat_start_s: PositiveFloat
    qb_retreat_end_s: PositiveFloat
    qb_retreat_yd: PositiveFloat
    qb_alignment_yd: PositiveFloat
    qb_lead_yd: PositiveFloat
    padding: PositiveFloat
    min_height: PositiveInt
    min_iou: Score
    joint_score: Score
    min_pose_frames: PositiveInt
    line_half_yd: PositiveFloat
    back_depth_yd: PositiveFloat
    max_depth_yd: PositiveFloat
    hands_down: Score
    lean_ratio: Score
    high_hips: Score
    shotgun_yd: PositiveFloat
    side_offset_yd: PositiveFloat
    min_margin: PositiveFloat
    min_side_margin: PositiveFloat
    weights_by_cue: dict[str, float]
    look_radius_yd: PositiveFloat
    max_angle_deg: PositiveFloat
    facing_middle_deg: float = Field(gt=0, lt=90)
    coverage_width_yd: PositiveFloat
    cushion_advantage_yd: PositiveFloat
    min_look_s: PositiveFloat
    max_pose_gap_s: PositiveFloat
    cone_half_deg: PositiveFloat
    cone_length_yd: PositiveFloat
    pocket_width_yd: PositiveFloat
    run_window_s: PositiveFloat
    max_turn_deg: PositiveFloat
    match_margin_deg: PositiveFloat
    min_receiver_yd: PositiveFloat


class ReadTheme(Record):
    pre_snap: bool
    vision_cone: bool
    read_counter: bool
    read_target: bool
    panel_width: PositiveInt
    panel_height: PositiveInt
    label_size: PositiveInt
    call_color: str = "#ffcb46"
    crossing_opacity: Score = 0.78
    hold_seconds: PositiveFloat
    result_seconds: PositiveFloat
    opacity: Score
    cone_opacity: Score
    cone_color: str
    fade_frames: PositiveInt


class GradeRule(Record):
    weight: PositiveFloat
    zero: float
    full: float
    label: str
    unit: str = ""

    @model_validator(mode="after")
    def valid(self) -> Self:
        if self.zero == self.full or not all(
            math.isfinite(x) for x in (self.weight, self.zero, self.full)
        ):
            raise ValueError("Grade ranges must have distinct finite endpoints and finite weights")
        return self


class GradingSettings(Record):
    minimum_confidence: Score
    flag_below: Score
    flag_coverage_below: Score
    roles: dict[str, dict[str, GradeRule]]


class CardTheme(Record):
    end_card: bool
    seconds: PositiveFloat
    short_seconds: PositiveFloat
    slide_seconds: PositiveFloat
    width: PositiveInt
    header: PositiveInt
    row_height: PositiveInt
    max_rows: PositiveInt
    opacity: Score
    field: str
    offense: str
    defense: str


class Settings(Record):
    grading: GradingSettings
    cards: CardTheme
    reads: ReadSettings
    read_overlay: ReadTheme
    metrics: MetricSettings
    ball: BallSettings
    play_overlay: PlayTheme
    field_overlay: FieldTheme
    field: FieldSettings
    markers: MarkerTheme
    tracking: TrackingSettings
    detection: DetectionSettings
    analysis: SceneSettings
    encode: Encoders
    debug: DebugTheme

    @classmethod
    def load(cls, root: Path = DEFAULT_CONFIG) -> Self:
        data = {}
        for name in ("pipeline.yaml", "theme.yaml"):
            data.update(yaml.safe_load((root / name).read_text(encoding="utf8")))
        # Existing two-file custom themes inherit the packaged card and grading defaults.
        if "cards" not in data:
            data["cards"] = yaml.safe_load((DEFAULT_CONFIG / "theme.yaml").read_text())["cards"]
        grades = root / "grading.yaml"
        if not grades.is_file():
            grades = DEFAULT_CONFIG / "grading.yaml"
        data.update(yaml.safe_load(grades.read_text(encoding="utf8")))
        return cls.model_validate(data)
