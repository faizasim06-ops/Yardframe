"""Field-plane orientation proxies. Helmet direction cannot establish eye gaze."""

from math import atan2, cos, degrees, hypot, radians, sin, tan
from typing import Literal

import numpy as np

from ..field.geometry import Matrix, project
from ..models import FacingInterval, Formation, Look, Media, Position, ReadInterval, ReadShot, Track
from ..settings import ReadSettings
from .pose import Pose


def delta(a: float, b: float) -> float:
    return (a - b + 180) % 360 - 180


def review_frame(study: ReadShot, media: Media, cfg: ReadSettings) -> int:
    """Choose a real pose near the middle of the longest supported view."""
    clock = media.seconds_at
    if study.facing:
        best = max(study.facing, key=lambda v: clock(v.last) - clock(v.first))
        first, last = best.first, best.last
    else:
        runs: list[list[Look]] = []
        for row in study.looks:
            if (
                not runs
                or clock(row.frame) - clock(runs[-1][-1].frame) > cfg.max_pose_gap_s
                or abs(delta(row.bearing_deg, runs[-1][-1].bearing_deg)) > cfg.max_turn_deg
            ):
                runs.append([])
            runs[-1].append(row)
        # Compare integer presentation ticks to break exact ties by sample density.
        run = max(
            runs, key=lambda rows: (media.pts[rows[-1].frame] - media.pts[rows[0].frame], len(rows))
        )
        first, last = run[0].frame, run[-1].frame
    midpoint = (clock(first) + clock(last)) / 2
    return min(
        (v.frame for v in study.looks if first <= v.frame <= last),
        key=lambda i: abs(clock(i) - midpoint),
    )


def orientation(pose: Pose, p: Position, h: Matrix, cfg: ReadSettings) -> Look | None:
    j = np.asarray(pose.joints)
    foot = np.asarray(p.foot_px)
    height = p.box_px[3] - p.box_px[1]
    q = min(pose.score, j[5, 2], j[6, 2])
    if q < cfg.joint_score or abs(np.linalg.det(h)) < 1e-9:
        return None
    inv = np.asarray(np.linalg.inv(h), dtype=np.float64)

    def axis(d: Matrix, perpendicular: bool) -> float | None:
        if np.linalg.norm(d) < height * cfg.axis_min_ratio:
            return None
        a, b = project(inv, np.array([foot - d / 2, foot + d / 2]))
        x, y = b - a
        if not np.isfinite([x, y]).all():
            return None
        return degrees(atan2(x, -y) if perpendicular else atan2(y, x))

    shoulder = axis(j[5, :2] - j[6, :2], True)
    if shoulder is None:
        return None
    head = None
    # Prefer a bilateral face axis. With just a profile, use only horizontal
    # displacement from the visible ear, never nose height as field depth.
    if j[0, 2] >= cfg.joint_score:
        for left, right in ((3, 4), (1, 2)):
            if min(j[left, 2], j[right, 2]) >= cfg.joint_score:
                head = axis(j[left, :2] - j[right, :2], True)
                if head is not None:
                    break
        if head is None and max(j[3:5, 2]) >= cfg.joint_score:
            ear = 3 + int(np.argmax(j[3:5, 2]))
            head = axis(np.array([j[0, 0] - j[ear, 0], 0.0]), False)
    bearing = shoulder
    if head is not None:
        turn = delta(head, shoulder)
        if abs(turn) > cfg.max_turn_deg:
            return None
        bearing += cfg.head_weight * turn
        q = min(q, j[0, 2], 0.6)
    else:
        q = min(q, 0.35)
    return Look(
        frame=p.frame,
        shoulder_deg=round(shoulder, 2),
        head_deg=round(head, 2) if head is not None else None,
        bearing_deg=round(delta(bearing, 0), 2),
        confidence=min(q, p.mapping_confidence or 0.0, p.confidence),
    )


def receiver(
    look: Look, qb: Position, peers: list[tuple[Track, Position]], f: Formation, cfg: ReadSettings
) -> str | None:
    origin = qb.field_yd or qb.local_yd
    if not origin or not f.direction_x or not f.offense or look.head_deg is None:
        return None
    matches = []
    for t, p in peers:
        xy = p.field_yd or p.local_yd
        if (
            t.team != f.offense
            or not xy
            or t.kind != "player"
            or min(p.confidence, p.mapping_confidence or 0.0, t.team_confidence or 0.0)
            < cfg.min_peer_score
        ):
            continue
        x, y = xy[0] - origin[0], xy[1] - origin[1]
        dist = hypot(x, y)
        if x * f.direction_x <= 0 or dist < cfg.min_receiver_yd:
            continue
        if (xy[0] - f.scrimmage_x_yd) * f.direction_x < 1 and abs(y) < cfg.pocket_width_yd:
            continue
        error = abs(delta(degrees(atan2(y, x)), look.bearing_deg))
        if error <= cfg.max_angle_deg and dist * tan(
            radians(error)
        ) <= cfg.look_radius_yd + dist * tan(radians(cfg.cone_half_deg)):
            matches.append((error, t.id))
    matches.sort()
    if not matches or (len(matches) > 1 and matches[1][0] - matches[0][0] < cfg.match_margin_deg):
        return None
    return matches[0][1]


def facing(
    looks: tuple[Look, ...],
    direction: int | None,
    media: Media,
    cfg: ReadSettings,
    *,
    include_backfield: bool = False,
) -> tuple[FacingInterval, ...]:
    """Group reliable head cues relative to the offense, independently of target IDs."""
    if not direction:
        return ()
    clock = media.seconds_at
    runs: list[FacingInterval] = []
    active: FacingInterval | None = None
    for row in looks:
        angle = delta(row.bearing_deg, 0 if direction > 0 else 180)
        if (
            row.head_deg is None
            or row.confidence < cfg.min_mapping_score
            or (abs(angle) > 90 and not include_backfield)
        ):
            active = None
            continue
        zone: Literal["left", "middle", "right", "backfield"] = "middle"
        if abs(angle) > 90 + cfg.facing_middle_deg:
            zone = "backfield"
        elif abs(angle) > cfg.facing_middle_deg:
            zone = "right" if angle > 0 else "left"
        if (
            active
            and active.zone == zone
            and 0 < clock(row.frame) - clock(active.last) <= cfg.max_pose_gap_s
        ):
            active = FacingInterval(
                zone=zone,
                first=active.first,
                last=row.frame,
                confidence=min(active.confidence, row.confidence),
            )
            runs[-1] = active
        else:
            active = FacingInterval(
                zone=zone, first=row.frame, last=row.frame, confidence=row.confidence
            )
            runs.append(active)
    return tuple(r for r in runs if clock(r.last) - clock(r.first) >= cfg.min_look_s)


def sustained(
    looks: list[Look], media: Media, cfg: ReadSettings
) -> tuple[tuple[Look, ...], tuple[ReadInterval, ...]]:
    """Reject isolated hits, ambiguous frames and long gaps. Revisits retain their index."""
    clock = media.seconds_at
    out: list[Look] = []
    intervals = []
    ids = []
    i = 0
    while i < len(looks):
        first = looks[i]
        tid = first.target_id
        end = i + 1
        while (
            tid
            and end < len(looks)
            and looks[end].target_id == tid
            and clock(looks[end].frame) - clock(looks[end - 1].frame) <= cfg.max_pose_gap_s
        ):
            end += 1
        group = looks[i:end]
        if tid and clock(group[-1].frame) - clock(first.frame) >= cfg.min_look_s:
            if tid not in ids:
                ids.append(tid)
            intervals.append(
                ReadInterval(
                    target_id=tid,
                    first=first.frame,
                    last=group[-1].frame,
                    confidence=min(row.confidence for row in group),
                )
            )
            out.extend(v.model_copy(update={"read_index": ids.index(tid) + 1}) for v in group)
        else:
            out.extend(v.model_copy(update={"target_id": None}) for v in group)
        i = end
    return tuple(out), tuple(intervals)


def smooth(rows: list[Look], media: Media, cfg: ReadSettings) -> list[Look]:
    out = []
    for row in rows:
        angles = [
            radians(t.bearing_deg)
            for t in rows
            if abs(media.seconds_at(t.frame) - media.seconds_at(row.frame)) <= cfg.max_pose_gap_s
            and (row.head_deg is None) == (t.head_deg is None)
            and abs(delta(row.bearing_deg, t.bearing_deg)) <= cfg.max_turn_deg
        ]
        angle = degrees(atan2(sum(map(sin, angles)), sum(map(cos, angles))))
        out.append(row.model_copy(update={"bearing_deg": round(angle, 2)}))
    return out
