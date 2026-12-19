"""Command line for local milestone runs."""

import argparse
import sys
from pathlib import Path
from typing import Never

import av
import cv2
import yaml
from tqdm import tqdm

from .models import ClipError
from .pipeline import analyze
from .roster import distances, parse_roster
from .settings import DEFAULT_CONFIG, Settings


class ProgressBar:
    def __init__(self) -> None:
        self.bar: tqdm[Never] | None = None

    def __call__(self, stage: str, completed: int, total: int) -> None:
        if self.bar is None:
            self.bar = tqdm(
                desc=stage,
                total=total,
                unit="frame" if total > 1 else "step",
                disable=not sys.stderr.isatty(),
            )
        self.bar.update(completed - self.bar.n)
        if completed == total:
            self.close()

    def close(self) -> None:
        if self.bar:
            self.bar.close()
            self.bar = None


def main() -> int:
    parser = argparse.ArgumentParser(prog="python -m nflclip", description="NFL Clip Analyzer")
    command = parser.add_subparsers(required=True).add_parser(
        "analyze", help="Inspect and render a clip"
    )
    command.add_argument("input", type=Path)
    command.add_argument("-o", "--output", type=Path, required=True)
    mode = command.add_mutually_exclusive_group()
    mode.add_argument(
        "--fast",
        dest="mode",
        action="store_const",
        const="fast",
        help="Nano detector on alternate frames and faster encode (default)",
    )
    mode.add_argument(
        "--quality",
        dest="mode",
        action="store_const",
        const="quality",
        help="Small detector on every game frame and higher quality encode",
    )
    command.set_defaults(mode="fast")
    command.add_argument(
        "--debug-overlay",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Show shot number and analysis status (on by default)",
    )
    command.add_argument("--no-tracking", action="store_true", help="Analyze shots only")
    command.add_argument(
        "--no-reads", action="store_true", help="Skip pre-snap and quarterback analysis"
    )
    command.add_argument("--pose-weights", type=Path, help="Trusted local pose checkpoint")
    command.add_argument("--no-grades", action="store_true", help="Skip grading and the end card")
    command.add_argument("--no-summary", action="store_true", help="Skip the summary PNG")
    command.add_argument("--no-metrics", action="store_true", help="Skip the player metrics report")
    command.add_argument("--no-field", action="store_true", help="Keep tracking in pixels only")
    command.add_argument("--no-ball", action="store_true", help="Skip play and football analysis")
    command.add_argument("--ball-weights", type=Path, help="Trusted local football checkpoint")
    command.add_argument("--weights", type=Path, help="Trusted local YOLO .pt weights")
    for flag, description in (
        ("player-markers", "Draw team foot rings"),
        ("referees", "Draw dashed rings for officials"),
        ("track-ids", "Label one track per team and officials"),
        ("yard-lines", "Project five-yard guides when calibrated"),
        ("scrimmage", "Draw the estimated line of scrimmage"),
        ("direction", "Show the direction of play when supported"),
        ("ball-marker", "Outline visible and fitted football positions"),
        ("ball-trail", "Draw a fading trail during flight"),
        ("possession", "Highlight the estimated carrier"),
        ("end-card", "Slide in the play grades"),
        ("pre-snap", "Show pre-snap call and outcome"),
        ("vision-cone", "Show estimated quarterback orientation"),
        ("read-counter", "Show supported read count and orientation source"),
        ("read-target", "Highlight a sustained likely target"),
        ("timeline", "Show timed play events"),
        ("primary-tackler", "Highlight a supported primary tackler on the mini-map"),
        ("minimap", "Plot tracked players on a top-down field"),
    ):
        command.add_argument(
            "--" + flag, action=argparse.BooleanOptionalAction, default=None, help=description
        )
    command.add_argument("--roster", type=Path, nargs="+", help="CSV with track_id,name")
    command.add_argument("--yards-to-go", action="append", default=[], metavar="SHOT=YARDS")
    for key in ("first-down", "pocket", "pressure-timer", "separation", "key-players"):
        command.add_argument("--" + key, action=argparse.BooleanOptionalAction, default=None)
    command.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG)
    command.add_argument("--cache-dir", type=Path, default=Path(".cache"))
    command.add_argument(
        "--no-cache", action="store_true", help="Skip both reading and writing cache"
    )
    args = parser.parse_args()
    bar = ProgressBar()
    try:
        cfg = Settings.load(args.config_dir)
        extra = {
            k: v
            for k, v in vars(args).items()
            if k in ("first_down", "pocket", "pressure_timer", "separation", "key_players")
            and v is not None
        }
        cfg = cfg.model_copy(update={"field_overlay": cfg.field_overlay.model_copy(update=extra)})
        names: dict[str, str] = {}
        for file in args.roster or []:
            identities = parse_roster(file.read_bytes())
            if names.keys() & identities.keys():
                raise ValueError("Duplicate track IDs in rosters.")
            names.update(identities)
        result = analyze(
            args.input,
            args.output,
            mode=args.mode,
            tracking=not args.no_tracking,
            weights=args.weights,
            player_markers=args.player_markers,
            referees=args.referees,
            track_ids=args.track_ids,
            field=not args.no_field,
            yard_lines=args.yard_lines,
            scrimmage=args.scrimmage,
            direction=args.direction,
            minimap=args.minimap,
            primary_tackler=args.primary_tackler,
            metrics=not args.no_metrics,
            grades=not args.no_grades,
            summary=not args.no_summary,
            end_card=args.end_card,
            reads=not args.no_reads,
            pose_weights=args.pose_weights,
            pre_snap=args.pre_snap,
            vision_cone=args.vision_cone,
            read_counter=args.read_counter,
            read_target=args.read_target,
            ball=not args.no_ball,
            ball_weights=args.ball_weights,
            ball_marker=args.ball_marker,
            ball_trail=args.ball_trail,
            possession=args.possession,
            timeline=args.timeline,
            debug=args.debug_overlay,
            settings=cfg,
            roster=names,
            yards_to_go=distances(args.yards_to_go),
            progress=bar,
            cache_dir=None if args.no_cache else args.cache_dir,
        )
    except (OSError, ClipError, ValueError, av.FFmpegError, cv2.error, yaml.YAMLError) as error:
        bar.close()
        print(f"nflclip: {error}", file=sys.stderr)
        return 1
    finally:
        bar.close()
    media = result.output
    print(
        f"Verified {media.frame_count} frames at {media.width}x{media.height}, "
        f"{media.average_fps} fps{' (variable)' if media.variable_rate else ''}, "
        f"{float(media.video_duration):.6f} s, {len(media.audio)} audio stream(s)."
    )
    for shot in result.analysis.segments:
        playback = "" if shot.playback == "unknown" else f"  {shot.playback}"
        print(
            f"  {shot.index:02d}  {shot.start_seconds:7.3f}-{shot.end_seconds:7.3f} s  "
            f"{shot.view}  ({shot.confidence:.2f}){playback}"
        )
    if result.tracking:
        if result.tracking.warning:
            print(f"nflclip: {result.tracking.warning}", file=sys.stderr)
        elif result.tracking.device:
            print(f"{result.tracking.weights} on {result.tracking.device}")
            for section in result.tracking.shots:
                refs = sum(t.kind == "referee" for t in section.tracks)
                print(
                    f"  {section.segment:02d}  {section.status}  "
                    f"{len(section.tracks)} tracks including {refs} official candidates"
                )
    if result.field:
        for calibration in result.field.shots:
            count = sum(f.yard_to_pixel is not None for f in calibration.frames)
            detail = f"{count} mapped frames" if count else calibration.reason
            formation = calibration.formation
            if formation and calibration.reference == "absolute":
                yard = min(formation.scrimmage_x_yd - 10, 110 - formation.scrimmage_x_yd)
                detail = f"{detail}, estimated LOS at {yard:.1f} yd"
            if formation and formation.direction:
                detail = f"{detail}, team {formation.offense} moving {formation.direction}"
            print(f"  {calibration.segment:02d}  {calibration.reference}  {detail}")
    if result.ball:
        if result.ball.warning:
            print(f"nflclip: {result.ball.warning}", file=sys.stderr)
        for play in result.ball.shots:
            events = ", ".join(
                f"{e.kind} {'~' if e.inferred else ''}{e.seconds:.2f}s" for e in play.events
            )
            print(f"  {play.segment:02d}  {play.status}  {events or play.reason}")
    if result.reads:
        if result.reads.warning:
            print(result.reads.warning, file=sys.stderr)
        for item in result.reads.shots:
            call = item.forecast
            if call and call.play:
                print(f"  {item.segment:02d}  Pre-snap {call.play} / {call.side or 'side unclear'}")
            if item.passer_id:
                distinct = item.read_count.value if item.read_count else "unresolved"
                print(f"      Distinct looks = {distinct}")
    if result.metrics:
        for group in result.metrics.shots:
            if group.players:
                print(
                    f"  {group.segment:02d}  {len(group.players)} measured tracks  {group.status}"
                )
                for key, metric in group.summary.items():
                    print(f"      {key} = {metric.value}  (confidence {metric.confidence:.2f})")
    actual = args.output.with_name(result.output_file)
    if result.warning:
        print(f"nflclip: {result.warning}", file=sys.stderr)
    if result.grades:
        for graded in result.grades.shots:
            if graded.grades:
                print(f"  {graded.segment:02d}  {len(graded.grades)} role grades")
    if result.summary_file:
        print(actual.with_name(result.summary_file))
    print(actual)
    print(actual.with_name(f"{actual.stem}_report.json"))
    # Downstream callers must not assume a requested MP4 exists after fallback.
    return 1 if result.warning else 0
