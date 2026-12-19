"""Associate an estimated tackle with one defender using evidence before the pile."""

from math import hypot
from statistics import median

from ..models import BallShot, Media, Position, ShotTracks, Tackler
from ..settings import BallSettings, MetricSettings


def proximity(a: Position, b: Position, cfg: BallSettings, threshold: float) -> float | None:
    """Image center distance relative to height, vetoed by reliable field separation."""
    x, y, r, s = a.box_px
    u, v, j, k = b.box_px
    gap = hypot(x + r - u - j, y + s - v - k) / (2 * max(1.0, s - y, k - v))
    if gap > cfg.tackle_near_heights:
        return None
    p = a.field_yd or a.local_yd
    q = b.field_yd or b.local_yd
    if (
        p
        and q
        and min(a.mapping_confidence or 0, b.mapping_confidence or 0) >= threshold
        and (hypot(p[0] - q[0], p[1] - q[1]) > cfg.tackle_near_yd)
    ):
        return None
    return gap


def primary(
    shot: BallShot, tracks: ShotTracks, media: Media, cfg: BallSettings, gates: MetricSettings
) -> Tackler | None:
    tackle = next((e for e in shot.events if e.kind == "tackle"), None)
    if not tackle or not tackle.track_id:
        return None
    players = {
        t.id: t
        for t in tracks.tracks
        if t.kind == "player" and t.team and (t.team_confidence or 0) >= gates.min_team_confidence
    }
    carrier = players.get(tackle.track_id)
    if not carrier:
        return None
    time = media.seconds_at
    finish = time(tackle.frame)
    owned = {p.frame for p in shot.possession if p.track_id == carrier.id}
    runner = {
        p.frame: p
        for p in carrier.positions
        if p.frame in owned and 0 <= finish - time(p.frame) <= cfg.tackle_window_s
    }
    candidates = []
    for tid, t in players.items():
        if t.team == carrier.team:
            continue
        support = 0.0
        frames: list[int] = []
        scores = []
        longest = duration = 0.0
        for p in t.positions:
            i = p.frame
            a = runner.get(i)
            if not a or min(a.confidence, p.confidence) < gates.min_confidence:
                continue
            gap = proximity(a, p, cfg, gates.min_confidence)
            if gap is None:
                continue
            if frames and i == frames[-1] + 1 and time(i) - time(i - 1) <= gates.max_frame_gap_s:
                dt = time(i) - time(i - 1)
                duration += dt
                support += dt * (1 - gap / (2 * cfg.tackle_near_heights))
                longest = max(longest, duration)
            else:
                duration = 0.0
            scores.append(min(a.confidence, p.confidence))
            frames.append(i)
        if (
            longest >= cfg.min_contact_seconds
            and frames
            and finish - time(frames[-1]) <= cfg.tackle_recent_s
        ):
            q = min(
                tackle.confidence,
                median(scores),
                t.team_confidence or 0.0,
                carrier.team_confidence or 0.0,
            )
            candidates.append((support, tid, frames, q))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    best, tid, frames, q = candidates[0]
    if q < gates.min_confidence or (
        len(candidates) > 1 and candidates[1][0] >= best * (1 - cfg.tackle_min_lead)
    ):
        return None
    # Review footage can highlight the approach, starting no earlier than the transfer.
    transfer = next(
        (
            e.frame
            for e in reversed(shot.events)
            if e.kind in {"handoff", "release", "pitch", "recovery"} and e.frame <= frames[0]
        ),
        min(owned),
    )
    start = next(
        i for i in range(transfer, tackle.frame + 1) if finish - time(i) <= cfg.tackle_highlight_s
    )
    return Tackler(
        track_id=tid,
        carrier_id=carrier.id,
        start_frame=start,
        end_frame=tackle.frame + 1,
        contact_frames=tuple(frames),
        confidence=round(q, 4),
        evidence="Sustained proximity before the estimated tackle. Identity inferred.",
    )
