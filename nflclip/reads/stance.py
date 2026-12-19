"""A pre-snap forecast accepts only the isolated opening and its pose observations."""

from collections import defaultdict
from itertools import pairwise
from math import atan2, degrees, hypot
from statistics import median
from typing import Literal

import numpy as np

from ..field.geometry import MID
from ..metrics.motion import measure
from ..models import Cue, Forecast, Measurement, Stance
from ..settings import ReadSettings
from .pose import Opening, Pose


def features(
    samples: list[Pose], cfg: ReadSettings, side_view: bool, dx: int
) -> dict[str, Measurement]:
    collected: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    for sample in samples:
        joints = sample.joints
        box = sample.crop.box
        h = max(1.0, box[3] - box[1])

        def add(key: str, value: float, *ids: int, current: Pose = sample) -> None:
            score = min(current.score, *(current.joints[k][2] for k in ids))
            if score >= cfg.joint_score:
                collected[key].append((current.crop.frame, value, score))

        for k in (0, 1):
            sx, sy, _ = joints[5 + k]
            hx, hy, _ = joints[11 + k]
            x, y, _ = joints[13 + k]
            u, v, _ = joints[15 + k]
            add("hip_drop_ratio", (hy - sy) / h, 5 + k, 11 + k)
            add("wrist_depth_ratio", (joints[9 + k][1] - box[1]) / h, 9 + k)
            if side_view:
                add("forward_lean_ratio", dx * (sx - hx) / h, 5 + k, 11 + k)
            if min(hypot(hx - x, hy - y), hypot(u - x, v - y)) > 0.06 * h:
                angle = degrees(
                    atan2(
                        abs((hx - x) * (v - y) - (hy - y) * (u - x)),
                        (hx - x) * (u - x) + (hy - y) * (v - y),
                    )
                )
                add("knee_deg", angle, 11 + k, 13 + k, 15 + k)
        if side_view:
            add("stagger_ratio", abs(joints[15][0] - joints[16][0]) / h, 15, 16)
    return {
        k: measure(
            median(v for _, v, _ in rows), median(q for _, _, q in rows), rows[-1][0], rows[0][0]
        )
        for k, rows in collected.items()
        if len({i for i, _, _ in rows}) >= cfg.min_pose_frames
    }


def forecast(opening: Opening, poses: tuple[Pose, ...], cfg: ReadSettings) -> Forecast | None:
    shot, team, field = opening
    f = field.formation
    if not f or not f.offense or not f.direction_x:
        return None
    dx = f.direction_x
    points = {}
    defenders = []
    for tr in team.tracks:
        if not tr.team or tr.kind != "player":
            continue
        rows = [
            (p.frame, xy, p.mapping_confidence)
            for p in tr.positions
            if shot.start_frame <= p.frame < shot.end_frame
            and p.mapping_confidence
            and p.mapping_confidence >= cfg.min_mapping_score
            and (xy := p.field_yd or p.local_yd)
        ]
        if len(rows) < cfg.min_pose_frames:
            continue
        x, y = np.median([xy for _, xy, _ in rows], axis=0)
        depth = float(dx * (f.scrimmage_x_yd - x))
        quality = min(tr.team_confidence or 0.0, median(q for _, _, q in rows))
        if tr.team == f.offense:
            points["pre-" + tr.id] = (depth, float(y), quality)
        elif depth <= 0 and quality >= cfg.min_peer_score:
            defenders.append((-depth, float(y), quality))
    core = [
        a
        for a in points.values()
        if abs(a[1] - MID) <= cfg.line_half_yd and -1 < a[0] < cfg.back_depth_yd
    ]
    if len(core) < 2:
        return None
    center = median(p[1] for p in core)
    baseline = median(p[0] for p in core)
    # A relative front offsets modest errors in the estimated scrimmage stripe.
    line = {
        k
        for k, (x, y, _) in points.items()
        if abs(y - center) <= cfg.line_half_yd and abs(x - baseline) < cfg.line_tolerance_yd
    }
    backs = {
        k
        for k, (x, y, _) in points.items()
        if abs(y - center) < cfg.line_half_yd
        and cfg.back_depth_yd <= x <= cfg.max_depth_yd
        and x - baseline > cfg.line_tolerance_yd
    }
    stances = []
    cushions: dict[bool, list[float]] = {True: [], False: []}
    for name, (depth, y, q) in points.items():
        role = "line" if name in line else "backfield" if name in backs else "wide"
        boxes = [
            p
            for p in poses
            if not p.crop.passer
            and p.crop.subject == name
            and shot.start_frame <= p.crop.frame < shot.end_frame
        ]
        data = features(boxes, cfg, field.view == "sideline", dx)

        def metric(value: float, score: float) -> Measurement:
            return measure(value, score, shot.end_frame - 1, shot.start_frame)

        data["depth_yd"] = metric(depth, q)
        data["right_offset_yd"] = metric(dx * (y - center), q)
        if role == "wide" and abs(y - center) > cfg.line_half_yd and q >= cfg.min_peer_score:
            # Compare depth from the same stripe, so a deeper slot alignment
            # cannot manufacture extra space. Unseen coverage stays unknown.
            nearby = [
                (distance, score)
                for distance, lateral, score in defenders
                if abs(y - lateral) <= cfg.coverage_width_yd
            ]
            if nearby:
                cushion, quality = min(nearby)
                data["defender_depth_yd"] = metric(cushion, min(q, quality))
                cushions[dx * (y - center) > 0].append(cushion)
        if name in line and len(line) > 1:
            gap, other = min((abs(y - points[k][1]), k) for k in line if k != name)
            data["neighbor_gap_yd"] = metric(gap, min(q, points[other][2]))
        stances.append(
            Stance(
                subject=name,
                group=role,
                features=data,
                pose_frames=tuple(b.crop.frame for b in boxes),
            )
        )
    cues = []

    def cue(name: str, reason: str) -> None:
        cues.append(Cue(name=name, reason=reason, contribution=cfg.weights_by_cue[name]))

    depths = [points[k][0] for k in backs]
    if depths and max(depths) - baseline >= cfg.deep_back_yd:
        cue("deep_back", "Deep back behind the line")
        if min(depths) - baseline >= cfg.deep_back_yd:
            cue("under_center", "No back at shotgun depth")
    elif depths and max(depths) >= cfg.shotgun_yd:
        cue("shotgun", "Shotgun-depth alignment")

    def line_feature(key: str) -> float | None:
        pool = [
            float(s.features[key].value) for s in stances if s.group == "line" and key in s.features
        ]
        return median(pool) if len(pool) >= 2 else None

    hand = line_feature("wrist_depth_ratio")
    if hand is not None:
        if hand >= cfg.hands_down:
            cue("hands_low", "Low hand placement")
        else:
            cue("hands_high", "Hands above turf")
    lean = line_feature("forward_lean_ratio")
    drop = line_feature("hip_drop_ratio")
    if lean is not None and drop is not None:
        if lean >= cfg.lean_ratio and drop <= cfg.high_hips:
            cue("leaning", "Forward lean, high hips")
        elif lean < cfg.lean_ratio and drop > cfg.high_hips:
            cue("upright", "Upright line stance")
    wide = [
        dx * (y - center)
        for k, (x, y, q) in points.items()
        if k not in line | backs and abs(y - center) > cfg.line_half_yd and q >= cfg.min_peer_score
    ]
    if len(wide) >= 3:
        cue("wide", "Three or more wide alignments")
    if len(wide) <= 1 and len(line) >= 4:
        cue("tight", "Compact offensive front")
    margin = sum(c.contribution for c in cues)
    chosen: Literal["run", "pass"] | None = None
    ordered = sorted(cues, key=lambda c: -abs(c.contribution))
    if len(cues) >= 2 and abs(margin) >= cfg.min_margin and len(line) >= 2:
        chosen = "pass" if margin > 0 else "run"
    side: Literal["left", "right"] | None = None
    reasons = []
    right = 0.0
    if chosen == "pass" and len(wide) >= 2:
        if cushions[True] and cushions[False]:
            advantage = max(cushions[True]) - max(cushions[False])
            if abs(advantage) >= cfg.cushion_advantage_yd:
                right = 1.0 if advantage > 0 else -1.0
                reasons.append(f"More room off the line by {abs(advantage):.1f} yd")
            else:
                reasons.append("Similar defensive depth on both sides")
        elif not defenders:
            right = float(sum(1 if v > 0 else -1 for v in wide))
            if right:
                reasons.append("More wide alignments on that side")
        else:
            reasons.append("Coverage comparison unavailable on one or both sides")
    elif chosen == "run" and backs:
        deepest = max(backs, key=lambda k: points[k][0])
        offset = dx * (points[deepest][1] - center)
        if abs(offset) >= cfg.side_offset_yd:
            right = 1.0 if offset > 0 else -1.0
            reasons.append("Offset back")
        offsets = sorted(dx * (points[k][1] - center) for k in line)
        if len(offsets) >= 4:
            gaps = sorted(
                ((b - a, (a + b) / 2) for a, b in pairwise(offsets)),
                reverse=True,
            )
            if (
                gaps[0][0] - gaps[1][0] > cfg.gap_difference_yd
                and abs(gaps[0][1]) > cfg.gap_offset_yd
            ):
                right += 1 if gaps[0][1] > 0 else -1
                reasons.append("Wider interior gap")
    if abs(right) >= cfg.min_side_margin:
        side = "right" if right > 0 else "left"
    evidence = min(f.direction_confidence or 0.0, median(v[2] for v in points.values()), 0.65)
    return Forecast(
        start_frame=shot.start_frame,
        frozen_frame=shot.end_frame - 1,
        play=chosen,
        side=side,
        margin=round(margin, 3),
        side_margin=right,
        confidence=round(evidence, 3),
        side_confidence=min(0.5, evidence) if side else None,
        side_evidence=tuple(reasons),
        cues=tuple(ordered),
        stances=tuple(stances),
    )
