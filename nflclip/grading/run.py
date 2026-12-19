"""Auditable per-role grades. No grade is produced from motion or presence alone."""

from collections import defaultdict

from ..metrics.window import ENDS
from ..models import (
    BallAnalysis,
    BallShot,
    Grade,
    GradeComponent,
    Grades,
    GradeShot,
    Measurement,
    Metrics,
    PlayerMetrics,
)
from ..settings import GradeRule, GradingSettings


def normalize(value: float, rule: GradeRule) -> float:
    return min(100.0, max(0.0, 100 * (value - rule.zero) / (rule.full - rule.zero)))


def grade_player(player: PlayerMetrics, cfg: GradingSettings) -> list[Grade]:
    pool: dict[str, list[Measurement]] = defaultdict(list)
    for values in (player.summary, *player.matchups.values()):
        for key, v in values.items():
            if not isinstance(v.value, str) and v.confidence >= cfg.minimum_confidence:
                pool[key].append(v)
    out = []
    for role, rules in cfg.roles.items():
        active = {k: r for k, r in rules.items() if pool[k]}
        if not active:
            continue
        total = sum(r.weight for r in active.values())
        coverage = total / sum(r.weight for r in rules.values())
        components = []
        confidence = 0.0
        for key, rule in active.items():
            # Multiple matchups share that metric's weight equally.
            weight = rule.weight / total / len(pool[key])
            for v in pool[key]:
                value = normalize(float(v.value), rule)
                confidence += v.confidence * weight
                components.append(
                    GradeComponent(
                        metric=key,
                        label=rule.label,
                        unit=rule.unit,
                        measurement=v,
                        zero=rule.zero,
                        full=rule.full,
                        configured_weight=rule.weight,
                        effective_weight=weight,
                        normalized=round(value, 4),
                        points=round(weight * value, 6),
                    )
                )
        out.append(
            Grade(
                track_id=player.track_id,
                role=role,
                score=round(sum(c.points for c in components)),
                confidence=round(confidence, 4),
                coverage=round(coverage, 4),
                low_confidence=confidence < cfg.flag_below or coverage < cfg.flag_coverage_below,
                components=tuple(components),
                missing=tuple(k for k in rules if k not in active),
            )
        )
    return out


def rank(grades: list[Grade], b: BallShot) -> list[Grade]:
    priority = [e.track_id for e in b.events if e.kind in ("release", "handoff", "pitch", "catch")]
    if b.primary_tackler:
        priority.append(b.primary_tackler.track_id)

    def order(g: Grade) -> tuple[int, bool, float, float, str]:
        i = priority.index(g.track_id) if g.track_id in priority else len(priority)
        return (i, g.low_confidence, -g.coverage, -g.confidence, g.track_id)

    return sorted(grades, key=order)


def highlights(shot: GradeShot, limit: int) -> list[Grade]:
    chosen: dict[str, Grade] = {}
    for g in shot.grades:
        chosen.setdefault(g.track_id, g)
    return list(chosen.values())[:limit]


def analyze_grades(metrics: Metrics, ball: BallAnalysis, cfg: GradingSettings) -> Grades:
    shots = []
    candidates = []
    for m, b in zip(metrics.shots, ball.shots, strict=True):
        values = []
        snap = any(e.kind == "snap" for e in b.events)
        if snap and m.status in ("measured", "partial"):
            for p in m.players:
                values.extend(grade_player(p, cfg))
        ended = any(e.kind in ENDS for e in b.events)
        notes = []
        if not values:
            notes.append("Insufficient role evidence for grading.")
        elif not ended:
            notes.append("Play end unknown. Grades cover observed action only.")
        if any(g.low_confidence for g in values):
            notes.append("Some grades rely on limited tracking confidence or component coverage.")
        shots.append(
            GradeShot(segment=m.segment, grades=tuple(rank(values, b)), limitations=tuple(notes))
        )
        if snap:
            candidates.append((bool(values), ended, len({g.track_id for g in values}), -m.segment))
    return Grades(
        shots=tuple(shots),
        parameters=cfg.model_dump(),
        summary_segment=-max(candidates)[-1] if candidates else None,
    )
