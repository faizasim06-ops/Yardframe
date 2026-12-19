"""Freeze the opening prediction independently, then inspect post-snap evidence."""

from pathlib import Path
from pickle import UnpicklingError
from typing import Literal

import numpy as np

from ..detect.people import Detections
from ..frames import Progress
from ..metrics.motion import measure
from ..models import (
    Analysis,
    BallAnalysis,
    BallShot,
    Comparison,
    FieldAnalysis,
    FieldShot,
    Forecast,
    Formation,
    Measurement,
    Media,
    PlayEvent,
    Position,
    QBWindow,
    ReadAnalysis,
    ReadShot,
    ShotTracks,
    Tracking,
)
from ..settings import Detector, ReadSettings, Settings
from .pose import Pose, observe, schedule
from .prefix import isolate
from .quarterback import quarterback
from .stance import forecast
from .vision import delta, facing, orientation, receiver, smooth, sustained

Paths = dict[str, dict[int, Position]]


def mapped(p: Position | None) -> tuple[float, float] | None:
    if not p or min(p.confidence, p.mapping_confidence or 0.0) < 0.25:
        return None
    return p.field_yd or p.local_yd


def comparison(
    call: Forecast | None,
    b: BallShot,
    paths: Paths,
    f: Formation | None,
    media: Media,
    cfg: ReadSettings,
) -> Comparison | None:
    action = next((e for e in b.events if e.kind == "release"), None)
    play: Literal["pass", "run"] = "pass" if action else "run"
    action = action or next((e for e in b.events if e.kind in ("handoff", "pitch")), None)
    if not action:
        return None
    finish = next(
        (
            e
            for e in b.events
            if e.kind in ("tackle", "out_of_bounds", "touchdown", "end", "incompletion")
        ),
        None,
    )
    caught = next((e for e in b.events if e.kind == "catch"), None)
    side: Literal["left", "right"] | None = None
    track = paths.get(action.track_id or "", {})
    start = mapped(track.get(action.frame))
    target = None
    frame = action.frame
    if play == "pass" and caught:
        frame = caught.frame
        target = mapped(paths.get(caught.track_id or "", {}).get(frame))
    if play == "run":
        after = next(
            (
                i
                for i in sorted(track)
                if media.seconds_at(i) - media.seconds_at(frame) >= cfg.run_window_s
            ),
            None,
        )
        if after and (not finish or after <= finish.frame):
            frame = after
            target = mapped(track[after])
    if start and target and f and f.direction_x:
        shift = (target[1] - start[1]) * f.direction_x
        if abs(shift) >= cfg.side_offset_yd:
            side = "right" if shift > 0 else "left"
    return Comparison(
        play=play,
        side=side,
        confidence=action.confidence,
        frame=finish.frame if finish else frame,
        play_match=(call.play == play) if call and call.play else None,
        side_match=(call.side == side) if call and call.side and side else None,
    )


def pocket(
    path: dict[int, Position],
    f: Formation | None,
    snap: PlayEvent,
    throw: PlayEvent,
    media: Media,
    cfg: ReadSettings,
) -> Measurement | None:
    start = mapped(path.get(snap.frame))
    if not start or not f or not f.direction_x:
        return None
    q = min(snap.confidence, throw.confidence, f.line_confidence, 0.65)
    for i in range(snap.frame, throw.frame + 1):
        xy = mapped(path.get(i))
        if not xy:
            return None
        q = min(q, path[i].mapping_confidence or 0.0, path[i].confidence)
        if (
            abs(xy[1] - start[1]) > cfg.pocket_width_yd
            or (xy[0] - f.scrimmage_x_yd) * f.direction_x > 0
            or i == throw.frame
        ):
            if i == snap.frame:
                return None
            return measure(media.seconds_at(i) - media.seconds_at(snap.frame), q, i, snap.frame)
    return None


def review(
    call: Forecast | None,
    poses: tuple[Pose, ...],
    media: Media,
    b: BallShot,
    t: ShotTracks,
    field: FieldShot,
    cfg: ReadSettings,
    window: QBWindow | None = None,
) -> ReadShot:
    snap = next((e for e in b.events if e.kind == "snap"), None)
    window = window or quarterback(t, field, b, media, cfg)
    notes = []
    if not snap:
        notes.append("No supported snap. Timing and receiver reads unavailable.")
    elif not call or not call.play:
        notes.append("Insufficient pre-snap alignment or conflicting cues.")
    elif not call.side:
        notes.append("No clear pre-snap side advantage.")
    if call and not any(s.pose_frames for s in call.stances):
        notes.append("Alignment only. No matched pose.")
    paths = {tr.id: {p.frame: p for p in tr.positions} for tr in t.tracks}
    f = field.formation
    actual = comparison(call, b, paths, f, media, cfg)
    throw = next((e for e in b.events if e.kind == "release"), None)
    if snap and not actual:
        notes.append("Snap only. No supported outcome.")
    if not window:
        notes.append("No reliable quarterback track.")
        return ReadShot(segment=b.segment, forecast=call, observed=actual, limitations=tuple(notes))
    clock = media.seconds_at
    qb = paths.get(window.track_id, {})
    passing = window.source == "release"
    matrices = {
        r.frame: np.asarray(r.yard_to_pixel, dtype=float) for r in field.frames if r.yard_to_pixel
    }
    raw = []
    for pose in poses:
        i = pose.crop.frame
        if (
            pose.crop.passer
            and pose.crop.subject == window.track_id
            and i in matrices
            and window.start_s <= clock(i) <= window.end_s
            and mapped(qb.get(i))
        ):
            sample = orientation(pose, qb[i], matrices[i], cfg)
            if sample:
                raw.append(sample)
    rows = []
    for look in smooth(raw, media, cfg):
        i = look.frame
        if (
            look.head_deg is None
            and f
            and f.direction_x
            and abs(delta(look.bearing_deg, 0 if f.direction_x > 0 else 180)) > 90
        ):
            continue
        peers = [
            (tr, paths[tr.id][i])
            for tr in t.tracks
            if tr.id != window.track_id and i in paths[tr.id]
        ]
        target = receiver(look, qb[i], peers, f, cfg) if f and passing else None
        q = look.confidence
        if target:
            tr, p = next((tr, p) for tr, p in peers if tr.id == target)
            q = min(q, p.mapping_confidence or 0.0, p.confidence, tr.team_confidence or 0.0)
        rows.append(look.model_copy(update={"target_id": target, "confidence": q}))
    looks, intervals = sustained(rows, media, cfg)
    zones = facing(looks, f.direction_x if f else None, media, cfg, include_backfield=not passing)
    if not looks:
        notes.append("No reliable quarterback pose on mapped frames.")
    if not passing or not snap or not throw:
        notes.append("Orientation only. No verified forward release.")
        return ReadShot(
            segment=b.segment,
            forecast=call,
            observed=actual,
            qb_window=window,
            looks=looks,
            facing=zones,
            limitations=tuple(notes),
        )
    count = None
    first = None
    caught = next((e for e in b.events if e.kind == "catch"), None)
    if intervals:
        q = min(s.confidence for s in intervals)
        count = measure(
            float(len({s.target_id for s in intervals})), q, intervals[-1].last, intervals[0].first
        )
        early = intervals[0]
        # Do not infer a negative from an off-camera receiver or an ID change.
        if (
            caught
            and caught.track_id
            and mapped(paths.get(caught.track_id, {}).get(throw.frame))
            and clock(early.first) - clock(snap.frame) <= cfg.min_look_s
        ):
            first = measure(
                early.target_id == caught.track_id,
                min(q, caught.confidence),
                caught.frame,
                early.first,
                caught.track_id,
            )
    else:
        notes.append("No sustained unambiguous receiver association.")
    if first is None:
        notes.append("First-read outcome unverified.")
    if any(v.head_deg is None for v in looks):
        notes.append("Shoulder-only samples cannot identify a receiver.")
    return ReadShot(
        segment=b.segment,
        forecast=call,
        observed=actual,
        passer_id=throw.track_id,
        qb_window=window,
        looks=looks,
        intervals=intervals,
        facing=zones,
        read_count=count,
        threw_to_first_read=first,
        time_to_throw_s=measure(
            clock(throw.frame) - clock(snap.frame),
            min(snap.confidence, throw.confidence),
            throw.frame,
            snap.frame,
        ),
        time_in_pocket_s=pocket(qb, f, snap, throw, media, cfg),
        limitations=tuple(notes),
    )


def analyze_reads(
    path: Path,
    analysis: Analysis,
    t: Tracking,
    field: FieldAnalysis,
    b: BallAnalysis,
    model: Detector,
    cfg: Settings,
    cache: Path | None,
    progress: Progress,
    detections: Detections | None = None,
) -> ReadAnalysis:
    pre = isolate(path, analysis, b, model, cfg, cache, progress, detections)
    windows = {}
    for play, tracks, section in zip(b.shots, t.shots, field.shots, strict=True):
        if window := quarterback(tracks, section, play, analysis.media, cfg.reads):
            windows[play.segment] = window
    crops = schedule(pre, analysis.media, t, windows, cfg.reads)
    warning = None
    sha = None
    poses: tuple[Pose, ...] = ()
    if crops:
        try:
            obs = observe(path, analysis.media, crops, cfg.reads, cache, progress)
            sha, poses = obs.weights_sha256, obs.poses
        except (
            ImportError,
            OSError,
            ValueError,
            RuntimeError,
            KeyError,
            AttributeError,
            EOFError,
            UnpicklingError,
        ) as err:
            warning = f"Pose unavailable. Using alignment only. {err}"
    shots = []
    for play, tracks, registration in zip(b.shots, t.shots, field.shots, strict=True):
        k = play.segment
        samples = tuple(p for p in poses if p.crop.segment == k)
        call = forecast(pre[k], samples, cfg.reads) if k in pre else None
        shots.append(
            review(
                call, samples, analysis.media, play, tracks, registration, cfg.reads, windows.get(k)
            )
        )
    return ReadAnalysis(weights_sha256=sha, warning=warning, shots=tuple(shots))
