"""Local, shot-aware YOLO inference. Raw boxes survive changes to tracking and drawing."""

import hashlib
import os
from pathlib import Path

import numpy as np
from pydantic import ValidationError

from ..frames import Progress, frames, oriented
from ..models import Analysis, Box, Record, Score, Segment
from ..settings import Detector
from ..utils import atomic_write, digest

PERSON = {"player", "players", "person", "football player"}
OFFICIAL = {"ref", "official", "referee", "referees"}


class Candidate(Record):
    box: Box
    score: Score
    official: bool | None


class Detections(Record):
    device: str
    weights_sha256: str
    samples: dict[int, tuple[Candidate, ...]]


def usable(shot: Segment) -> bool:
    return shot.view == "wide_game" and shot.playback == "unknown"


def schedule(analysis: Analysis, stride: int) -> set[int]:
    wanted: set[int] = set()
    for shot in analysis.segments:
        if usable(shot):
            wanted.update(range(shot.start_frame, shot.end_frame, stride))
            wanted.add(shot.end_frame - 1)
    return wanted


def local_runtime() -> None:
    # Configure before importing Ultralytics. Missing models must never trigger a download.
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".cache/ultralytics").absolute()))
    os.environ.setdefault("MPLCONFIGDIR", str(Path(".cache/matplotlib").absolute()))


def device_name() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _predict(
    path: Path,
    analysis: Analysis,
    model: Detector,
    threshold: float,
    wanted: set[int],
    progress: Progress,
    device: str,
) -> dict[int, tuple[Candidate, ...]]:
    from ultralytics import YOLO

    network = YOLO(str(model.weights.resolve()), task="detect")
    classes = {k: str(v).lower().strip() for k, v in network.names.items()}
    keep = [k for k, v in classes.items() if v in PERSON | OFFICIAL]
    if not any(classes[k] in PERSON for k in keep):
        raise ValueError("Weights must have a person or player class.")
    explicit = any(classes[k] in OFFICIAL for k in keep)
    samples: dict[int, tuple[Candidate, ...]] = {}
    for i, frame in frames(path, analysis.media):
        if i not in wanted:
            continue
        view = oriented(
            np.asarray(frame.to_ndarray(format="bgr24"), dtype=np.uint8), analysis.media.rotation
        )
        result = network.predict(
            np.ascontiguousarray(view),
            classes=keep,
            conf=threshold,
            imgsz=model.size,
            device=device,
            verbose=False,
            save=False,
        )[0]
        samples[i] = tuple(
            Candidate(
                box=(round(x, 2), round(y, 2), round(r, 2), round(b, 2)),
                score=round(score, 5),
                official=classes[int(k)] in OFFICIAL if explicit else None,
            )
            for x, y, r, b, score, k in result.boxes.data.cpu().tolist()
            if r > x and b > y
        )
        progress(f"Detect ({device})", len(samples), len(wanted))
    return samples


def detect(
    path: Path,
    analysis: Analysis,
    model: Detector,
    threshold: float,
    cache: Path | None,
    progress: Progress,
) -> tuple[Detections, str]:
    if model.weights.suffix != ".pt" or not model.weights.is_file():
        raise FileNotFoundError(f"Missing local weights {model.weights}. Run make models.")
    sha = digest(model.weights)
    wanted = schedule(analysis, model.stride)
    token = (sha, model.size, threshold, sorted(wanted), analysis.media.rotation)
    key = "people-v1-" + hashlib.sha256(repr(token).encode()).hexdigest()[:20]
    if cache:
        record = cache / (key + ".json")
        try:
            saved = Detections.model_validate_json(record.read_bytes())
            if saved.samples.keys() == wanted and saved.weights_sha256 == sha:
                progress("Cached detections", 1, 1)
                return saved, key
        except (OSError, ValidationError):
            pass
    local_runtime()
    device = device_name()
    try:
        samples = _predict(path, analysis, model, threshold, wanted, progress, device)
    except (RuntimeError, NotImplementedError):
        if device == "cpu":
            raise
        device = "cpu"
        samples = _predict(path, analysis, model, threshold, wanted, progress, device)
    result = Detections(device=device, weights_sha256=sha, samples=samples)
    if cache:
        atomic_write(record, result.model_dump_json())
    return result, key
