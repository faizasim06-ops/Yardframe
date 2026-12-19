"""One ephemeral VM handles one clip. No file names, URLs or commands from clients."""

import hmac
import json
import os
import subprocess
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MAX_BYTES = 64 * 1024 * 1024
CHUNK = 3 * 1024 * 1024
FILES = {
    "/film": ("review.mp4", "video/mp4"),
    "/report": ("review_report.json", "application/json"),
    "/card": ("review_summary.png", "image/png"),
    "/plays": ("plays.json", "application/json"),
}


def scenes(report):
    from nflclip.reads.vision import review_frame
    from nflclip.settings import Settings

    cfg = Settings.load().reads
    media = report.analysis.media
    result = []
    for i, shot in enumerate(report.analysis.segments):
        if shot.view != "wide_game":
            continue
        reads = report.reads.shots[i] if report.reads else None
        call = reads.forecast if reads else None
        ball = report.ball.shots[i] if report.ball else None
        grades = report.grades.shots[i].grades if report.grades else ()
        tracks = report.tracking.shots[i]
        prediction = None
        if call and call.play:
            prediction = " ".join(v for v in (call.play, call.side) if v).capitalize()
        result.append(
            {
                "label": f"Shot {shot.index:02}　/　Wide",
                "start": shot.start_seconds,
                "end": shot.end_seconds,
                "freeze": media.seconds_at(review_frame(reads, media, cfg))
                if reads and reads.looks
                else None,
                "prediction": prediction or "Unclear",
                "cues": [cue.reason for cue in call.cues[:2]]
                if prediction
                else [
                    "Timing paused during possible replay"
                    if shot.playback != "unknown"
                    else "No reliable pre-snap read in this shot"
                ],
                "facing": [f.zone.title() for f in reads.facing] if reads else [],
                "events": [e.model_dump(mode="json") for e in ball.events] if ball else [],
                "grades": [g.model_dump(mode="json") for g in grades[:3]],
                "tracks": len(tracks.tracks),
            }
        )
    return result


def validate(source):
    """Accept self-contained MP4/MOV only. Bound decoding before model inference."""
    info = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-f",
            "mov",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height,nb_frames,duration",
            "-of",
            "json",
            str(source),
        ],
        timeout=12,
        check=True,
        capture_output=True,
    )
    data = json.loads(info.stdout)
    streams = data["streams"]
    (video,) = [s for s in streams if s["codec_type"] == "video"]
    if not (
        0.3 <= float(data["format"]["duration"]) <= 20.05
        and 0.3 <= float(video["duration"]) <= 20.05
        and 2 <= int(video["nb_frames"]) <= min(1205, 60.1 * float(video["duration"]) + 1)
        and video["codec_name"] in {"h264", "hevc", "av1", "mpeg4"}
        and min(video["width"], video["height"]) >= 120
        and max(video["width"], video["height"]) <= 1920
        and video["width"] * video["height"] <= 1920 * 1080
        and len(streams) <= 6
    ):
        raise ValueError("Unsupported clip")
    return video


class Job:
    def __init__(self, root):
        self.root = root
        self.lock = threading.Lock()
        self.received = 0
        self.state = {"phase": "upload"}
        self.source = root / "input.mp4"

    def progress(self, stage, done, total):
        self.state = {"phase": "running", "stage": stage, "done": done, "total": total}

    def process(self):
        error = "Try a playable MP4 or MOV, up to 20 seconds, 1080p and 60 fps."
        try:
            self.progress("Checking video", 0, 1)
            meta = validate(self.source)
            # Preserve every encoded video sample. Re-encoding before analysis can
            # erase a small ball or helmet and alter the evidence for a read.
            source = self.root / "film.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-nostdin",
                    "-protocol_whitelist",
                    "file",
                    "-f",
                    "mov",
                    "-i",
                    str(self.source),
                    "-map",
                    "0:v:0",
                    "-map",
                    "0:a:0?",
                    "-map_metadata",
                    "-1",
                    "-map_chapters",
                    "-1",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-ac",
                    "2",
                    "-t",
                    "20.05",
                    "-frames:v",
                    "1205",
                    str(source),
                ],
                check=True,
                timeout=50,
                capture_output=True,
            )
            if validate(source)["nb_frames"] != meta["nb_frames"]:
                raise ValueError("Container conversion changed the frame count")
            self.source.unlink()
            error = "Try a shorter, continuous sideline shot at normal speed."
            self.progress("Loading models", 0, 1)
            from nflclip.pipeline import analyze

            report = analyze(
                source,
                self.root / "review.mp4",
                mode="quality",
                minimap=True,
                cache_dir=None,
                progress=self.progress,
            )
            if not report.tracking or report.tracking.warning:
                raise RuntimeError("Player detector unavailable")
            shots = scenes(report)
            if not any(s["tracks"] for s in shots):
                error = "No players tracked. Try a wide, pre-snap sideline or All-22 angle."
                raise ValueError("No tracks")
            (self.root / "plays.json").write_text(json.dumps(shots, allow_nan=False))
            self.state = {
                "phase": "ready",
                "sizes": {k: (self.root / f).stat().st_size for k, (f, _) in FILES.items()},
            }
        except Exception:
            traceback.print_exc(limit=4)
            self.state = {"phase": "failed", "message": error}
        finally:
            self.source.unlink(missing_ok=True)
            (self.root / "film.mp4").unlink(missing_ok=True)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, data=b"", kind="application/json"):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Cache-Control", "private, no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Access-Control-Allow-Origin", self.server.origin)
        self.send_header(
            "Access-Control-Allow-Headers", "Authorization, Content-Type, X-Offset, X-Total"
        )
        self.send_header("Access-Control-Allow-Methods", "POST, GET, OPTIONS")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self):
        self.reply(204)

    def authorized(self):
        return hmac.compare_digest(self.headers.get("Authorization", "").encode(), self.server.auth)

    def do_GET(self):
        if not self.authorized():
            return self.reply(403)
        job = self.server.job
        if self.path == "/status":
            return self.reply(200, job.state)
        key, _, offset = self.path.partition("?offset=")
        if job.state["phase"] != "ready" or key not in FILES:
            return self.reply(404)
        if not offset.isdigit() or len(offset) > 9 or int(offset) >= job.state["sizes"][key]:
            return self.reply(400)
        name, kind = FILES[key]
        with (job.root / name).open("rb") as f:
            f.seek(int(offset))
            return self.reply(200, f.read(CHUNK), kind)

    def do_POST(self):
        if not self.authorized() or self.path != "/clip":
            return self.reply(403)
        job = self.server.job
        try:
            offset = int(self.headers["X-Offset"])
            total = int(self.headers["X-Total"])
            size = int(self.headers["Content-Length"])
        except (TypeError, ValueError):
            return self.reply(400)
        if not (0 < size <= CHUNK and 0 <= offset < offset + size <= total <= MAX_BYTES):
            return self.reply(413)
        with job.lock:
            if offset != job.received or job.state["phase"] != "upload":
                return self.reply(409)
            self.connection.settimeout(30)
            data = self.rfile.read(size)
            if len(data) != size:
                return self.reply(400)
            with job.source.open("ab") as f:
                f.write(data)
            job.received += size
            if job.received == total:
                job.progress("Checking video", 0, 1)
                threading.Thread(target=job.process, daemon=True).start()
            return self.reply(200, {"received": job.received})


if __name__ == "__main__":
    with (
        tempfile.TemporaryDirectory() as root,
        ThreadingHTTPServer(("0.0.0.0", 8080), Handler) as server,
    ):
        server.job = Job(Path(root))
        server.auth = b"Bearer " + os.environ.pop("JOB_TOKEN").encode()
        server.origin = os.environ.pop("WEB_ORIGIN")
        server.serve_forever()
