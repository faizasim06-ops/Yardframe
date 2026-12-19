"""Compute confidence-scored summaries and frame series without modifying the video layers."""

from ..detect.people import usable
from ..models import (
    Analysis,
    BallAnalysis,
    FieldAnalysis,
    Metrics,
    MetricShot,
    PlayerMetrics,
    Tracking,
)
from ..settings import MetricSettings
from .carry import carrier, pursuit
from .motion import measure, motion
from .passing import line, pocket, rush, separation
from .routes import routes
from .window import Window


def play(w: Window) -> None:
    if not w.snap:
        w.notes.append("No supported snap. Motion spans the observed shot only.")
        return
    if not w.end:
        w.notes.append("Play end unknown. Motion totals cover observed footage only.")
    release = w.event("release")
    catch = w.event("catch")
    exchange = w.event("handoff") or catch
    if release and release.track_id in w.paths and release.track_id:
        qb = release.track_id
        pocket(w, qb, release)
        outcome = catch or w.event("incompletion")
        if (
            outcome
            and outcome.frame > release.frame
            and (not catch or catch.other_track_id in (None, qb))
        ):
            w.stats[qb]["completed_pass"] = measure(
                catch is not None,
                min(release.confidence, outcome.confidence),
                outcome.frame,
                release.frame,
                catch.track_id if catch else None,
            )
        if (
            w.dx
            and w.direction_q >= w.cfg.min_confidence
            and w.teams.get(qb) == w.offense
            and qb in w.teams
        ):
            blockers, rushers = line(w, qb)
            rush(w, qb, release, blockers, rushers)
            routes(w, release, catch, blockers)
            for tid, stats in list(w.stats.items()):
                if "route_depth_yd" in stats:
                    separation(w, tid, release, w.snap.confidence)
        if catch and catch.track_id:
            receiver = catch.track_id
            for e in (release, catch):
                separation(w, receiver, e, catch.confidence)
                key = f"separation_at_{e.kind}_yd"
                if key not in w.stats[receiver]:
                    w.notes.append(f"No reliable target-defender pair at {e.kind}.")
                else:
                    w.summary["target_" + key] = w.stats[receiver][key]
            for d in w.opponents(receiver):
                pursuit(
                    w,
                    receiver,
                    d,
                    release.frame,
                    catch.frame,
                    min(release.confidence, catch.confidence, w.pair_q(receiver, d)),
                    False,
                )
    elif not exchange:
        w.notes.append("No confirmed transfer. Role-dependent metrics withheld.")
    if exchange:
        carrier(w, exchange)


def analyze_metrics(
    analysis: Analysis,
    tracking: Tracking,
    field: FieldAnalysis,
    ball: BallAnalysis | None,
    cfg: MetricSettings,
) -> Metrics:
    results = []
    for shot, tracks, section in zip(analysis.segments, tracking.shots, field.shots, strict=True):
        events = ball.shots[shot.index - 1] if ball else None
        eligible = usable(shot)
        if not eligible or section.reference not in {"absolute", "relative"}:
            results.append(
                MetricShot(
                    segment=shot.index,
                    start_frame=shot.start_frame,
                    end_frame=shot.end_frame,
                    status="paused" if not eligible else "unavailable",
                    limitations=(
                        section.reason or "No supported field coordinates or live playback.",
                    ),
                )
            )
            continue
        w = Window(shot, analysis.media, tracks, section, events, cfg)
        play(w)
        if events and (tackler := events.primary_tackler):
            metrics = w.matchups[tackler.track_id][tackler.carrier_id]
            metrics["likely_primary_tackler"] = measure(
                True,
                tackler.confidence,
                tackler.contact_frames[-1],
                tackler.contact_frames[0],
                tackler.carrier_id,
            )
            metrics.pop("possible_missed_tackle", None)
        players = []
        for tid, tr in w.tracks.items():
            stats = w.stats[tid]
            samples = motion(w.paths[tid], w.clock, cfg, stats)
            if samples or stats or w.matchups[tid]:
                players.append(
                    PlayerMetrics(
                        track_id=tid,
                        team=tr.team,
                        motion=samples,
                        summary=stats,
                        matchups=w.matchups[tid],
                    )
                )
        if not players:
            w.notes.append("No sufficiently long calibrated player tracks.")
        results.append(
            MetricShot(
                segment=shot.index,
                start_frame=w.first,
                end_frame=w.stop,
                status=("partial" if w.notes else "measured") if players else "unavailable",
                players=tuple(players),
                summary=w.summary,
                pocket_space_yd=tuple(w.space),
                limitations=tuple(w.notes),
            )
        )
    return Metrics(shots=tuple(results), parameters=cfg.model_dump())
