"""Find a QB orientation window without requiring a completed pass or creating events."""

from statistics import median

from ..field.geometry import MID
from ..models import Analysis, BallShot, FieldShot, Media, QBWindow, ShotTracks
from ..settings import ReadSettings


def pose_views(analysis: Analysis) -> Analysis:
    """Allow geometry on speed-uncertain wide shots for pose estimation only."""
    return analysis.model_copy(
        update={
            "segments": tuple(
                s.model_copy(update={"playback": "unknown"})
                if s.view == "wide_game" and s.playback == "possible_slow_motion"
                else s
                for s in analysis.segments
            )
        }
    )


def retreat(
    tracks: ShotTracks, field: FieldShot, media: Media, start: float, cfg: ReadSettings
) -> str | None:
    """Require one central offensive player to pull clear behind the front.

    A pitch can be assigned to a crossing player. Compare depth over time
    independently of the ball's nearest torso at the instant of transfer.
    """
    form = field.formation
    if not form or not form.direction_x or not form.offense:
        return None
    ranked = []
    for tr in tracks.tracks:
        if (
            tr.kind != "player"
            or tr.team != form.offense
            or (tr.team_confidence or 0) < cfg.min_peer_score
        ):
            continue
        before, after = [], []
        for row in tr.positions:
            xy = row.field_yd or row.local_yd
            if not xy or min(row.mapping_confidence or 0, row.confidence) < cfg.min_mapping_score:
                continue
            dt = media.seconds_at(row.frame) - start
            point = form.direction_x * (form.scrimmage_x_yd - xy[0]), xy[1]
            if -cfg.pre_seconds <= dt <= cfg.min_window:
                before.append(point)
            elif cfg.qb_retreat_start_s <= dt <= cfg.qb_retreat_end_s:
                after.append(point)
        if min(len(before), len(after)) < cfg.min_pose_frames:
            continue
        initial = median(x for x, _ in before)
        depth = median(x for x, _ in after)
        lateral = median(y for _, y in after)
        if (
            0 < initial <= cfg.max_depth_yd
            and abs(median(y for _, y in before) - MID) <= cfg.qb_alignment_yd
            and abs(lateral - MID) <= cfg.pocket_width_yd
            and depth >= cfg.back_depth_yd
            and depth - initial >= cfg.qb_retreat_yd
        ):
            ranked.append((depth, tr.id))
    ranked.sort(reverse=True)
    if not ranked or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < cfg.qb_lead_yd):
        return None
    return ranked[0][1]


def quarterback(
    tracks: ShotTracks, field: FieldShot, play: BallShot, media: Media, cfg: ReadSettings
) -> QBWindow | None:
    clock = media.seconds_at
    snap = next((e.frame for e in play.events if e.kind == "snap"), None)
    if snap is None:
        # Use the end of the opening alignment as a search anchor only.
        # This does not provide a snap time or authorize live-speed metrics.
        form = field.formation
        if form and form.sample_frames:
            start = clock(form.sample_frames[-1])
            identity = retreat(tracks, field, media, start, cfg)
            if identity:
                return QBWindow(
                    track_id=identity,
                    start_s=clock(form.sample_frames[0]),
                    end_s=start + cfg.qb_window_s,
                    source="dropback",
                )
        return None
    start = clock(snap)
    first = max(0.0, start - cfg.pre_seconds)
    end = start + cfg.qb_window_s
    for e in play.events:
        if e.frame < snap:
            continue
        if e.kind == "release" and e.track_id:
            return QBWindow(
                track_id=e.track_id, start_s=start, end_s=clock(e.frame), source="release"
            )
        if e.kind == "handoff" and e.other_track_id:
            return QBWindow(
                track_id=e.other_track_id, start_s=first, end_s=clock(e.frame), source="handoff"
            )
        if e.kind in {"pitch", "handoff", "catch", "tackle", "end", "out_of_bounds", "fumble"}:
            end = min(end, clock(e.frame))
            break
    # A sustained snap recipient provides direct evidence even if the throw is lost.
    if any(p.phase == "snap" and p.source != "fit" for p in play.positions):
        owners = [
            p for p in play.possession if start <= clock(p.frame) <= min(end, start + cfg.qb_snap_s)
        ]
        if (
            len({p.track_id for p in owners}) == 1
            and clock(owners[-1].frame) - clock(owners[0].frame) >= cfg.min_look_s
        ):
            return QBWindow(track_id=owners[0].track_id, start_s=first, end_s=end, source="snap")
    identity = retreat(tracks, field, media, start, cfg)
    form = field.formation
    if form and not form.direction_x and not form.offense:
        # On a short goal-line view, the fronts can be too close to resolve.
        # Only accept the pitch source if the retreat independently agrees.
        pitch = next((e for e in play.events if e.kind == "pitch"), None)
        caught = next((e for e in play.events if e.kind == "catch"), None)
        teams = {t.id: t.team for t in tracks.tracks if t.kind == "player"}
        if pitch and caught and pitch.track_id and caught.track_id and pitch.frame < caught.frame:
            team = teams.get(pitch.track_id)
            if team and team == teams.get(caught.track_id):
                candidates = set()
                for dx in (-1, 1):
                    assumed = form.model_copy(update={"direction_x": dx, "offense": team})
                    view = field.model_copy(update={"formation": assumed})
                    if candidate := retreat(tracks, view, media, start, cfg):
                        candidates.add(candidate)
                if candidates == {pitch.track_id}:
                    identity = pitch.track_id
    if identity:
        return QBWindow(track_id=identity, start_s=first, end_s=end, source="dropback")
    return None
