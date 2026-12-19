"""Stage only the approved two-pass example and the browser client for Vercel."""

import json
import shutil
import subprocess
from pathlib import Path

from hosted.source import source_archive
from nflclip.models import Report
from nflclip.reads.vision import review_frame
from nflclip.settings import Settings
from nflclip.utils import digest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / ".cache/deploy/yardframe"
TOOLS = ROOT / ".cache/yardframe-tools"
SAMPLE = ROOT / "outputs/milestone11/003"
VIDEO_HASH = "ae502045358c87ceb6c908bde31d34c3a0c1270fc82a28be1c7e5b1eb134a413"
SOURCE_HASH = "da6f60159ae9108082d409c65a95fbc332c7bb0804427116cf23593f9d0f3f2b"
MODEL_HASH = "4b59100025bea1235a84c1038879a6cccc9f6c49f5e41144e91e74d99e780993"


def assets() -> None:
    packages = TOOLS / "node_modules"
    cutter = packages / "mediabunny"
    bundle = cutter / "dist/bundles/mediabunny.min.mjs"
    if digest(bundle) != "e3792bdb58f6ea8de3d74a30b380057661a7621447a54df21090a0b3c8da8d8b":
        raise ValueError("Expected mediabunny 1.66.8")
    shutil.copyfile(bundle, OUT / "mediabunny.mjs")
    cfg = packages / "@mediapipe/tasks-vision"
    model = TOOLS / "person.tflite"
    if digest(model) != MODEL_HASH:
        raise ValueError("Unexpected browser model")
    shutil.copyfile(model, OUT / model.name)
    shutil.copyfile(cfg / "vision_bundle.mjs", OUT / "vision.mjs")
    (OUT / "wasm").mkdir(exist_ok=True)
    for src in (cfg / "wasm").iterdir():
        if src.suffix in {".wasm", ".js"}:
            shutil.copyfile(src, OUT / "wasm" / src.name)
    licenses = [
        "Mediabunny 1.66.8 by Vanilagy and contributors. MPL-2.0. Source available at "
        "https://registry.npmjs.org/mediabunny/-/mediabunny-1.66.8.tgz",
        (cutter / "LICENSE").read_text(),
        "Google MediaPipe Tasks Vision and EfficientDet-Lite0\nhttps://developers.google.com/edge/mediapipe/solutions/vision/object_detector\n",
        (TOOLS / "Apache.txt").read_text(),
    ]
    for name, weights in [("inter", [400, 700]), ("space-mono", [400]), ("russo-one", [400])]:
        base = packages / "@fontsource" / name
        licenses.extend([name, (base / "LICENSE").read_text()])
        for weight in weights:
            shutil.copyfile(
                base / "files" / f"{name}-latin-{weight}-normal.woff2",
                OUT / f"{name}-{weight}.woff2",
            )
    (OUT / "licenses.txt").write_text("\n".join(licenses))


def build() -> None:
    video = SAMPLE / "review.mp4"
    report = Report.model_validate_json((SAMPLE / "review_report.json").read_bytes())
    if digest(video) != VIDEO_HASH or report.source_sha256 != SOURCE_HASH or report.roster:
        raise ValueError("Only the approved, roster-free sample may be published.")
    if not report.reads or not report.ball or not report.grades:
        raise ValueError("Incomplete sample")
    if OUT.exists():
        allowed = {
            "yardframe-source.zip",
            "index.html",
            "design.css",
            "mark.svg",
            "review.js",
            "tracker.js",
            "api",
            "api/quality.js",
            "quality.js",
            "package.json",
            "vercel.json",
            "analysis.mp4",
            "card.png",
            "poster.jpg",
            "plays.json",
            "report.json",
            "vision.mjs",
            "mediabunny.mjs",
            "trim.js",
            "person.tflite",
            "licenses.txt",
            "inter-400.woff2",
            "inter-700.woff2",
            "space-mono-400.woff2",
            "russo-one-400.woff2",
            "wasm",
            *(
                f"wasm/vision_wasm{suffix}_internal.{ext}"
                for suffix in ("", "_nosimd")
                for ext in ("js", "wasm")
            ),
        }
        for item in OUT.rglob("*"):
            if item.is_symlink() or item.relative_to(OUT).as_posix() not in allowed:
                raise ValueError(f"Unexpected deployment file: {item.name}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "api").mkdir(exist_ok=True)
    for name in (
        "api/quality.js",
        "quality.js",
        "package.json",
        "index.html",
        "design.css",
        "mark.svg",
        "review.js",
        "tracker.js",
        "trim.js",
        "vercel.json",
    ):
        shutil.copyfile(ROOT / "web" / name, OUT / name)
    assets()
    source_archive(OUT / "yardframe-source.zip")
    shutil.copyfile(video, OUT / "analysis.mp4")
    shutil.copyfile(SAMPLE / "review_summary.png", OUT / "card.png")
    media = report.analysis.media
    scenes = []
    for i in (1, 2):
        reads = report.reads.shots[i]
        call = reads.forecast
        if not call:
            raise ValueError("Missing pre-snap call")
        freeze = review_frame(reads, media, Settings.load().reads)
        scenes.append(
            {
                "start": report.analysis.segments[i].start_seconds,
                "freeze": media.seconds_at(freeze),
                "prediction": " ".join(v for v in (call.play, call.side) if v).capitalize(),
                "cues": [
                    cue.reason.replace("Shotgun-depth alignment", "Shotgun depth")
                    for cue in call.cues[:2]
                ],
                "facing": [f.zone.title() for f in reads.facing],
                "events": [e.model_dump() for e in report.ball.shots[i].events],
                "grades": [g.model_dump() for g in report.grades.shots[i].grades[:3]],
            }
        )
    (OUT / "plays.json").write_text(json.dumps(scenes, allow_nan=False))
    data = report.model_dump(
        mode="json", include={"reads", "metrics", "ball", "grades", "tracking", "field"}
    )
    (OUT / "report.json").write_text(json.dumps(data, separators=(",", ":"), allow_nan=False))
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-ss",
            str(scenes[0]["freeze"]),
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(OUT / "poster.jpg"),
        ],
        check=True,
    )


if __name__ == "__main__":
    build()
