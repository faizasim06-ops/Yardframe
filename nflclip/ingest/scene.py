"""Streaming, conservative shot segmentation without learned weights."""

from collections import deque
from dataclasses import dataclass, field
from itertools import chain, pairwise
from pathlib import Path

import av
import cv2
import numpy as np
from numpy.typing import NDArray

from ..frames import ImageArray, Progress, frames, oriented
from ..models import Box, Corner, Evidence, Media, Segment, View
from ..settings import SceneSettings

FloatArray = NDArray[np.float32]
EdgeMask = NDArray[np.bool_]


def _corner_score(region: FloatArray | NDArray[np.float64]) -> float:
    """Score a corner oriented from its outer tip toward the frame center.

    Keep the full area for tickers. Also check the outer quadrant, where a small
    watermark can otherwise be diluted by a large patch of empty turf.
    """
    height, width = region.shape
    outer = region[: max(1, height // 2), : max(1, width // 2)]
    overall = float(region.mean())
    return (overall + max(overall, float(outer.mean()))) / 2


def graphics_regions(edges: EdgeMask, media: Media, cfg: SceneSettings) -> tuple[Box, ...]:
    """Find persistent, edge-dense bugs on the upper/lower margins in display pixels."""
    h, w = edges.shape
    dw, dh = (media.height, media.width) if media.rotation % 180 else (media.width, media.height)
    mask = edges.astype(np.uint8)
    band = round(h * cfg.lower_band_height)
    mask[band : h - band] = 0
    joined = cv2.dilate(mask, np.ones((5, 9), np.uint8))
    regions = []
    for contour in cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < cfg.graphics_min_width * w or bw < bh:
            continue
        if mask[y : y + bh, x : x + bw].mean() >= cfg.graphics_density:
            regions.append((x * dw / w, y * dh / h, (x + bw) * dw / w, (y + bh) * dh / h))
    return tuple(regions)


def _thumbnail(frame: av.VideoFrame, rotation: int, cfg: SceneSettings) -> ImageArray:
    scale = min(1.0, cfg.thumbnail_width / frame.width, cfg.max_thumbnail_height / frame.height)
    small = frame.reformat(
        width=max(1, round(frame.width * scale)),
        height=max(1, round(frame.height * scale)),
        format="bgr24",
    )
    return np.ascontiguousarray(oriented(np.asarray(small.to_ndarray(), dtype=np.uint8), rotation))


def _field_lines(hsv: ImageArray, turf: ImageArray, cfg: SceneSettings) -> bool:
    """Look for at least two distinct, approximately parallel white markings."""
    height, width = hsv.shape[:2]
    paint = cv2.inRange(
        hsv, np.array((0, 0, cfg.line_min_value)), np.array((180, cfg.line_max_saturation, 255))
    )
    # Exclude white jerseys, logos and other bright regions detached from turf.
    radius = max(1, round(min(height, width) * cfg.paint_turf_radius))
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    paint = cv2.bitwise_and(paint, cv2.dilate(turf, kernel))
    length = max(1, round(min(width, height) * cfg.min_line_height))
    lines = cv2.HoughLinesP(
        paint,
        1,
        np.pi / 180,
        length,
        minLineLength=length,
        maxLineGap=round(height * cfg.max_line_gap),
    )
    if lines is None:
        return False
    segments = lines[:, 0, :].astype(float)
    vectors = segments[:, 2:] - segments[:, :2]
    angles = np.arctan2(vectors[:, 1], vectors[:, 0])
    centers = (segments[:, :2] + segments[:, 2:]) / 2
    # Angles wrap after 180 degrees. A pair's separation is measured normal to the line.
    for i, angle in enumerate(angles):
        parallel = np.abs(np.sin(angles[i + 1 :] - angle)) < np.sin(
            np.deg2rad(cfg.parallel_tolerance_deg)
        )
        offsets = (centers[i + 1 :] - centers[i]) @ [-np.sin(angle), np.cos(angle)]
        if np.any(parallel & (np.abs(offsets) > min(width, height) * cfg.line_spacing)):
            return True
    return False


def _center_color(hsv: ImageArray, turf: ImageArray, cfg: SceneSettings) -> float:
    """Fraction of the center occupied by one saturated, non-field hue family."""
    h, w = turf.shape
    y, x = int(h * (1 - cfg.center_fraction) / 2), int(w * (1 - cfg.center_fraction) / 2)
    center = hsv[y : h - y, x : w - x]
    if not center.size:
        return 0.0
    eligible = (
        (turf[y : h - y, x : w - x] == 0)
        & (center[:, :, 1] >= cfg.color_min_saturation)
        & (center[:, :, 2] >= cfg.dark_luma)
    )
    hist = cv2.calcHist([center], [0], eligible.astype(np.uint8), [cfg.color_hue_bins], [0, 180])
    # Combine adjacent bins, including red at both ends of OpenCV's hue circle.
    return float(np.max(hist + np.roll(hist, 1))) / eligible.size


def classify(e: Evidence, cfg: SceneSettings) -> tuple[View, float]:
    """Heuristic view labels. Ambiguity is never grounds to declare a replay or live speed."""
    turf = e.turf_fraction
    if turf >= cfg.wide_turf and e.lined_frame_fraction >= cfg.wide_lined_frames:
        return "wide_game", min(cfg.strong_cap, (turf + e.lined_frame_fraction) / 2)
    if (
        turf <= cfg.graphic_max_turf
        and e.flat_fraction >= cfg.graphic_min_flat
        and e.dark_fraction <= cfg.graphic_max_dark
    ):
        return "graphic", min(cfg.strong_cap, e.flat_fraction)
    if turf <= cfg.crowd_max_turf and e.edge_fraction >= cfg.crowd_edges:
        return "crowd", min(cfg.weak_cap, e.edge_fraction)
    if cfg.tight_turf <= turf < cfg.wide_turf and e.lined_frame_fraction < cfg.wide_lined_frames:
        return "tight", min(cfg.weak_cap, turf / cfg.wide_turf)
    if cfg.sideline_turf <= turf < cfg.tight_turf and e.edge_fraction >= cfg.crowd_edges:
        return "sideline", min(cfg.weak_cap, turf / cfg.tight_turf)
    if (
        turf < cfg.tight_turf
        and e.lined_frame_fraction < cfg.wide_lined_frames
        and cfg.tight_min_edges <= e.edge_fraction < cfg.crowd_edges
        and e.center_color_fraction is not None
        and e.center_color_fraction >= cfg.tight_min_color
        and e.dark_fraction < cfg.graphic_max_dark
        and e.flat_fraction < cfg.graphic_min_flat
    ):
        return "tight", min(cfg.weak_cap, e.center_color_fraction)
    return "unknown", 0.0


@dataclass
class Shot:
    start: int
    boundary: float | None
    turf: list[float] = field(default_factory=list)
    center_color: list[float] = field(default_factory=list)
    lined: int = 0
    repeated: int = 0
    cycles: int = 0
    was_repeat: bool = False
    hold_seconds: float = 0.0
    longest_hold: float = 0.0
    edges: float = 0
    flat: float = 0
    dark: float = 0
    edge_sum: FloatArray | None = None

    def add(
        self,
        hsv: ImageArray,
        gray: ImageArray,
        diff: float | None,
        cfg: SceneSettings,
        interval: float = 0.0,
    ) -> None:
        mask = cv2.inRange(hsv, np.array(cfg.turf_min_hsv), np.array(cfg.turf_max_hsv)).astype(
            np.uint8, copy=False
        )
        self.turf.append(cv2.countNonZero(mask) / mask.size)
        self.center_color.append(_center_color(hsv, mask, cfg))
        if self.turf[-1] >= cfg.tight_turf:
            self.lined += int(_field_lines(hsv, mask, cfg))
        edges = cv2.Canny(gray, cfg.edge_low, cfg.edge_high)
        if self.edge_sum is None:
            self.edge_sum = np.zeros_like(gray, dtype=np.float32)
        self.edge_sum += edges / 255
        self.edges += cv2.countNonZero(edges) / edges.size
        gradient = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        self.flat += float(np.mean(gradient < cfg.flat_gradient))
        self.dark += float(np.mean(gray < cfg.dark_luma))
        # A static pre-snap hold should not, by itself, trigger a slow-motion flag.
        repeat = diff is not None and diff < cfg.repeat_difference
        self.repeated += int(repeat)
        self.cycles += int(self.was_repeat and not repeat)
        self.was_repeat = repeat
        self.hold_seconds = self.hold_seconds + interval if repeat else 0.0
        self.longest_hold = max(self.hold_seconds, self.longest_hold)

    def lower_edges(self, cfg: SceneSettings) -> EdgeMask:
        """Retain only stable edge locations near the bottom of the picture."""
        assert self.edge_sum is not None
        height = max(1, round(self.edge_sum.shape[0] * cfg.lower_band_height))
        return self.edge_sum[-height:] >= len(self.turf) * cfg.persistent_edge_fraction

    def finish(self, index: int, media: Media, cfg: SceneSettings) -> Segment:
        n = len(self.turf)
        end = self.start + n
        assert self.edge_sum is not None
        # Persistent edges receive more weight than edges that move across the shot.
        density = (self.edge_sum / n) ** 2
        height, width = density.shape
        h = max(1, round(height * cfg.corner_height))
        w = max(1, round(width * cfg.corner_width))
        corners: dict[Corner, float] = {
            "top_left": _corner_score(density[:h, :w]),
            "top_right": _corner_score(density[:h, -w:][:, ::-1]),
            "bottom_left": _corner_score(density[-h:, :w][::-1, :]),
            "bottom_right": _corner_score(density[-h:, -w:][::-1, ::-1]),
        }
        evidence = Evidence(
            turf_fraction=float(np.median(self.turf)),
            lined_frame_fraction=self.lined / n,
            edge_fraction=self.edges / n,
            flat_fraction=self.flat / n,
            dark_fraction=self.dark / n,
            center_color_fraction=float(np.median(self.center_color)),
            longest_hold_seconds=self.longest_hold,
            repeat_fraction=self.repeated / max(1, n - 1),
            repeat_cycles=self.cycles,
            corner_density=corners,
        )
        view, confidence = classify(evidence, cfg)
        suspect = (
            evidence.repeat_fraction >= cfg.repeat_fraction
            and view != "graphic"
            and self.cycles >= cfg.repeat_cycles
            and self.cycles / n >= cfg.min_repeat_cycle_fraction
        )
        return Segment(
            index=index,
            start_frame=self.start,
            end_frame=end,
            start_seconds=media.seconds_at(self.start),
            end_seconds=media.seconds_at(end),
            view=view,
            confidence=confidence,
            boundary_score=self.boundary,
            playback="possible_slow_motion" if suspect else "unknown",
            status_corner=min(corners, key=corners.__getitem__),
            graphics_px=graphics_regions(
                self.edge_sum >= n * cfg.persistent_edge_fraction, media, cfg
            ),
            evidence=evidence,
        )


def _check_replay(
    shot: Segment, before: EdgeMask, during: EdgeMask, after: EdgeMask, cfg: SceneSettings
) -> Segment:
    """Look for a freeze while a persistent graphic disappears, then returns.

    Neither a held pre-snap frame nor a changed score graphic suffices on its own.
    The view describes geometry. The separate playback flag carries uncertainty.
    """
    if before.shape != during.shape or after.shape != during.shape:
        return shot
    shared = before & after
    coverage = float(shared.mean())
    missing = float((~during[shared]).mean()) if shared.any() else None
    evidence = shot.evidence.model_copy(
        update={"shared_lower_edge_fraction": coverage, "missing_lower_edge_fraction": missing}
    )
    suspect = (
        shot.view == "wide_game"
        and evidence.longest_hold_seconds is not None
        and evidence.longest_hold_seconds >= cfg.replay_hold_seconds
        and coverage >= cfg.replay_min_shared_edges
        and missing is not None
        and missing >= cfg.replay_min_missing_fraction
    )
    return shot.model_copy(
        update={"evidence": evidence, "playback": "possible_replay" if suspect else shot.playback}
    )


def _cut(distance: float, change: float, before: float, after: float, cfg: SceneSettings) -> bool:
    """A hard transition is more abrupt than ongoing camera movement on either side."""
    abrupt = distance >= cfg.cut_histogram and change >= cfg.cut_difference
    return (abrupt or change >= cfg.strong_difference) and (
        change >= cfg.cut_motion_ratio * max(before, after)
    )


def segment(
    path: Path, media: Media, cfg: SceneSettings, progress: Progress
) -> tuple[Segment, ...]:
    """Use both spatial change and color drift to discriminate cuts from normal pans."""
    result: list[Segment] = []
    masks: deque[EdgeMask] = deque(maxlen=3)

    def finish(current: Shot) -> None:
        result.append(current.finish(len(result) + 1, media, cfg))
        masks.append(current.lower_edges(cfg))
        if len(masks) == 3:
            result[-2] = _check_replay(result[-2], masks[0], masks[1], masks[2], cfg)

    shot = Shot(0, None)
    last_hist: FloatArray | None = None
    thumbnails = (_thumbnail(frame, media.rotation, cfg) for _, frame in frames(path, media))
    before = change = 0.0
    # A single thumbnail of lookahead allows comparing both sides without buffering a shot.
    for i, (image, following) in enumerate(pairwise(chain(thumbnails, (None,)))):
        assert image is not None
        after = 0.0 if following is None else float(cv2.absdiff(following, image).mean()) / 255
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.uint8, copy=False)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.uint8, copy=False)
        bins = cfg.histogram_bins
        color = cv2.calcHist([hsv], [0, 1], None, [bins, bins], [0, 180, 0, 256])
        luma = cv2.calcHist([gray], [0], None, [bins], [0, 256])
        hist = np.concatenate((color.ravel(), luma.ravel())) / (2 * gray.size)
        diff = None
        if last_hist is not None:
            distance = float(np.abs(hist - last_hist).sum()) / 2
            diff = change
            age = media.seconds_at(i) - media.seconds_at(shot.start)
            if age >= cfg.min_shot_seconds and _cut(distance, change, before, after, cfg):
                finish(shot)
                shot = Shot(i, min(1.0, max(distance, diff)))
                diff = None
        interval = float(media.duration_at(i - 1) * media.time_base) if i else 0.0
        shot.add(hsv, gray, diff, cfg, interval)
        before, change = change, after
        last_hist = hist.astype(np.float32, copy=False)
        progress("Segment", i + 1, media.frame_count)
    finish(shot)
    return tuple(result)
