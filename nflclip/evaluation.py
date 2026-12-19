"""Score frozen pre-snap calls against independent labels and measure stage availability."""

import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import Field

from .batch import Run
from .detect.people import usable
from .metrics.window import ENDS
from .models import Record, Report
from .utils import atomic_write

Play = Literal["run", "pass"]
Side = Literal["left", "right"]
Key = tuple[str, int]


class Label(Record):
    source_sha256: str = Field(pattern="^[0-9a-f]{64}$")
    segment: int = Field(ge=1)
    start_frame: int = Field(ge=0)
    end_frame: int = Field(gt=0)
    label: Play
    result: str = Field(min_length=1, max_length=250)
    side: Side | None = None

    @property
    def key(self) -> Key:
        return self.source_sha256, self.segment


def read_labels(path: Path) -> dict[Key, Label]:
    labels: dict[Key, Label] = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(Label.model_fields):
            raise ValueError("Expected CSV header " + ",".join(Label.model_fields))
        for row in reader:
            if not row.get("side"):
                row["side"] = None
            item = Label.model_validate(row)
            if not item.result.strip() or item.key in labels:
                raise ValueError(f"Blank result or duplicate shot on line {reader.line_num}")
            labels[item.key] = item
    return labels


def save_labels(path: Path, labels: dict[Key, Label]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(Label.model_fields))
    writer.writeheader()
    for key in sorted(labels):
        writer.writerow(labels[key].model_dump())
    atomic_write(path, stream.getvalue())


class Shot(Record):
    clip: str
    segment: int
    start_s: float
    end_s: float
    view: str
    eligible: bool
    frames: int
    player_frames: int
    mapped: int
    ball_seen: int
    ball_fit: int
    from_snap_frames: int = 0
    from_snap_seen: int = 0
    from_snap_detector: int = 0
    from_snap_visual: int = 0
    from_snap_fit: int = 0
    possession: int
    events: tuple[str, ...]
    metric_tracks: int
    grades: int
    play: Play | None
    side: Side | None
    orientations: int
    facing: tuple[str, ...] = ()
    read_count: bool
    note: str
    truth: Label | None


def extract(name: str, report: Report, labels: dict[Key, Label]) -> list[Shot]:
    """Count unique frames, never detections. Include unsupported shots for auditing."""
    shots = []
    for data in (
        report.tracking,
        report.field,
        report.ball,
        report.reads,
        report.metrics,
        report.grades,
    ):
        if data and len(data.shots) != len(report.analysis.segments):
            raise ValueError(f"Missing or extra shot records in {name}")
    for i, s in enumerate(report.analysis.segments):
        key = report.source_sha256, s.index
        label = labels.get(key)
        if label and (label.start_frame, label.end_frame) != (s.start_frame, s.end_frame):
            raise ValueError(f"Shot boundaries changed for {name} shot {s.index}. Relabel it.")
        t = report.tracking.shots[i] if report.tracking else None
        field = report.field.shots[i] if report.field else None
        ball = report.ball.shots[i] if report.ball else None
        study = report.reads.shots[i] if report.reads else None
        metrics = report.metrics.shots[i] if report.metrics else None
        grade = report.grades.shots[i] if report.grades else None
        for stage in (t, field, ball, study, metrics, grade):
            if stage and stage.segment != s.index:
                raise ValueError(f"Shot alignment error in {name}")
        players = (
            {p.frame for tr in t.tracks if tr.kind == "player" for p in tr.positions}
            if t
            else set()
        )
        mapped = {f.frame for f in field.frames if f.yard_to_pixel is not None} if field else set()
        positions = ball.positions if ball else ()
        detector = {p.frame for p in positions if p.source == "detector"}
        visual = {p.frame for p in positions if p.source == "visual"} - detector
        seen = detector | visual
        fitted = ({p.frame for p in ball.positions} - seen) if ball else set()
        held = {p.frame for p in ball.possession} if ball else set()
        if any(
            not s.start_frame <= j < s.end_frame for j in players | mapped | seen | fitted | held
        ):
            raise ValueError(f"Frame outside shot in {name}")
        events = tuple(e.kind for e in ball.events) if ball else ()
        call = study.forecast if study else None
        snap = next((e.frame for e in ball.events if e.kind == "snap"), None) if ball else None
        cutoff = snap if snap is not None else s.end_frame
        if call and call.play and (snap is None or not s.start_frame <= call.frozen_frame < snap):
            raise ValueError(f"Forecast not frozen before snap in {name} shot {s.index}")
        reasons: list[str] = []
        if not usable(s):
            reasons.append(s.playback if s.playback != "unknown" else s.view)
        else:
            if not players:
                reasons.append("No player positions")
            if not mapped:
                reasons.append("No field mapping")
            if not seen:
                reasons.append("No observed ball")
            if snap is None:
                reasons.append("No snap")
            elif not call or not call.play:
                reasons.append("No forecast")
        shots.append(
            Shot(
                clip=name,
                segment=s.index,
                start_s=s.start_seconds,
                end_s=s.end_seconds,
                view=s.view,
                eligible=usable(s),
                frames=s.end_frame - s.start_frame,
                player_frames=len(players),
                mapped=len(mapped),
                ball_seen=len(seen),
                ball_fit=len(fitted),
                from_snap_frames=s.end_frame - cutoff,
                from_snap_seen=sum(i >= cutoff for i in seen),
                from_snap_detector=sum(i >= cutoff for i in detector),
                from_snap_visual=sum(i >= cutoff for i in visual),
                from_snap_fit=sum(i >= cutoff for i in fitted),
                possession=len(held),
                events=events,
                metric_tracks=sum(
                    bool(p.motion or p.summary or p.matchups) for p in metrics.players
                )
                if metrics
                else 0,
                grades=len(grade.grades) if grade else 0,
                play=call.play if call else None,
                side=call.side if call and call.play else None,
                orientations=len(study.looks) if study else 0,
                facing=tuple(v.zone for v in study.facing) if study else (),
                read_count=bool(study and study.read_count is not None),
                note=" · ".join(reasons),
                truth=label,
            )
        )
    return shots


class Rate(Record):
    count: int
    total: int
    fraction: float | None

    def display(self) -> str:
        if self.fraction is None:
            return "— (0/0)"
        return f"{self.fraction:.1%} ({self.count:,}/{self.total:,})"


def rate(count: int, total: int) -> Rate:
    return Rate(count=count, total=total, fraction=count / total if total else None)


def coverage(shots: list[Shot]) -> dict[str, Rate]:
    active = [s for s in shots if s.eligible]
    frames = sum(s.frames for s in active)
    snaps = [s for s in active if "snap" in s.events]
    after = sum(s.from_snap_frames for s in snaps)
    observed = sum(s.from_snap_seen for s in snaps)
    passes = [s for s in snaps if "release" in s.events]
    wide_clips = {s.clip for s in shots if s.view == "wide_game"}
    return {
        "Eligible shots": rate(len(active), len(shots)),
        "Eligible frames": rate(frames, sum(s.frames for s in shots)),
        "Player positions": rate(sum(s.player_frames for s in active), frames),
        "Field registration": rate(sum(s.mapped for s in active), frames),
        "Ball observed": rate(sum(s.ball_seen for s in active), frames),
        "Ball including fitted gaps": rate(sum(s.ball_seen + s.ball_fit for s in active), frames),
        "Ball observed from snap": rate(observed, after),
        "Detector from snap": rate(sum(s.from_snap_detector for s in snaps), after),
        "Visual from snap": rate(sum(s.from_snap_visual for s in snaps), after),
        "Ball from snap with fits": rate(observed + sum(s.from_snap_fit for s in snaps), after),
        "Possession": rate(sum(s.possession for s in active), frames),
        "Snap detected": rate(len(snaps), len(active)),
        "Play end detected": rate(
            sum(bool(ENDS.intersection(s.events)) for s in snaps),
            len(snaps),
        ),
        "Pre-snap call": rate(sum(s.play is not None for s in snaps), len(snaps)),
        "Clips with QB orientation": rate(
            len({s.clip for s in shots if s.orientations} & wide_clips), len(wide_clips)
        ),
        "QB orientation": rate(sum(bool(s.orientations) for s in snaps), len(snaps)),
        "Sustained QB facing": rate(sum(bool(s.facing) for s in snaps), len(snaps)),
        "Distinct reads": rate(sum(s.read_count for s in passes), len(passes)),
        "Player measurements": rate(sum(s.metric_tracks > 0 for s in active), len(active)),
        "Role grades": rate(sum(s.grades > 0 for s in active), len(active)),
    }


def accuracy(shots: list[Shot]) -> dict[str, Rate]:
    # A tagged shot with no snap or a playback pause still counts as an abstention.
    tagged = [s for s in shots if s.truth]
    called = [s for s in tagged if s.play]
    correct = sum(s.play == s.truth.label for s in called if s.truth)
    passes = [s for s in tagged if s.truth and s.truth.label == "pass"]
    sides = [s for s in tagged if s.truth and s.truth.side]
    decided = [s for s in sides if s.side]
    return {
        "Snaps on labeled plays": rate(sum("snap" in s.events for s in tagged), len(tagged)),
        "Releases on labeled passes": rate(sum("release" in s.events for s in passes), len(passes)),
        "Calls on labeled plays": rate(len(called), len(tagged)),
        "Run/pass accuracy when called": rate(correct, len(called)),
        "Correct across all labels": rate(correct, len(tagged)),
        "Side calls on labeled sides": rate(len(decided), len(sides)),
        "Side accuracy when called": rate(
            sum(s.side == s.truth.side for s in decided if s.truth), len(decided)
        ),
    }


class Summary(Record):
    mode: str
    exports: Rate
    errors: dict[str, str]
    duplicates: dict[str, str]
    excluded: list[str]
    videos: dict[str, str]
    warnings: dict[str, list[str]]
    coverage: dict[str, Rate]
    accuracy: dict[str, Rate]
    confusion: dict[str, dict[str, int]]
    by_clip: dict[str, dict[str, Rate]]
    shots: list[Shot]


def summarize(root: Path, run: Run, labels: dict[Key, Label], exclude: set[str]) -> Summary:
    unknown = exclude - {c.name for c in run.clips}
    if unknown:
        raise ValueError(f"Unknown exclusions: {sorted(unknown)}")
    rows = []
    errors = {}
    duplicates = {}
    warnings = {}
    videos = {}
    per_clip = {}
    for c in run.clips:
        if c.name in exclude:
            continue
        if c.duplicate_of:
            duplicates[c.name] = c.duplicate_of
        elif c.error:
            errors[c.name] = c.error
        else:
            report = c.read(root, run.mode)
            videos[c.name] = str(Path(c.report or "").parent / Path(report.output_file).name)
            notices = [
                report.warning,
                report.tracking and report.tracking.warning,
                report.ball and report.ball.warning,
                report.reads and report.reads.warning,
            ]
            if any(notices):
                warnings[c.name] = [n for n in notices if n]
            shots = extract(c.name, report, labels)
            per_clip[c.name] = coverage(shots)
            rows.extend(shots)
            del report
    used = [s.truth.key for s in rows if s.truth]
    if set(used) != set(labels) or len(used) != len(labels):
        raise ValueError("Unmatched or repeated labeled shots. Check source hashes and exclusions.")
    confusion = {}
    for actual in ("run", "pass"):
        counts: Counter[str] = Counter(
            s.play or "abstain" for s in rows if s.truth and s.truth.label == actual
        )
        confusion[actual] = {k: counts[k] for k in ("run", "pass", "abstain")}
    return Summary(
        mode=run.mode,
        exports=rate(len(per_clip), len(per_clip) + len(errors)),
        errors=errors,
        duplicates=duplicates,
        excluded=sorted(exclude),
        videos=videos,
        warnings=warnings,
        coverage=coverage(rows),
        accuracy=accuracy(rows),
        confusion=confusion,
        by_clip=per_clip,
        shots=rows,
    )


def save(root: Path, summary: Summary) -> None:
    from .scorecard import html_report

    atomic_write(root / "evaluation.json", json.dumps(summary.model_dump(), indent=2) + "\n")
    atomic_write(root / "evaluation.html", html_report(summary))
