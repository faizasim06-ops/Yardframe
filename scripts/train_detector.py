"""Fine-tune from a trusted local checkpoint and a local YOLO detection export."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import yaml

from nflclip.detect.people import OFFICIAL, PERSON, device_name, local_runtime
from nflclip.settings import PACKAGE


def validate_export(source: Path, task: str) -> dict[str, object]:
    raw = yaml.safe_load(source.read_text(encoding="utf8"))
    if not isinstance(raw, dict) or "download" in raw:
        raise ValueError("Supply a local YOLO export without a download directive.")
    root = (source.parent / str(raw.get("path") or ".")).resolve()
    names = raw.get("names")
    if isinstance(names, dict):
        labels = {int(k): v for k, v in names.items()}
        if sorted(labels) != list(range(len(labels))):
            raise ValueError("Use contiguous zero-based class IDs.")
        names = [labels[i] for i in range(len(labels))]
    if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
        raise ValueError("Expected a list or mapping of class names.")
    classes = {n.strip().lower() for n in names}
    if task == "people" and (not classes & PERSON or not classes & OFFICIAL):
        raise ValueError("A people export must contain player and referee classes.")
    if task == "ball" and not classes & {"ball", "football", "sports ball"}:
        raise ValueError("Missing football class.")
    result: dict[str, object] = {"path": str(root), "names": names}
    for split in ("train", "val"):
        field = raw.get(split)
        if not isinstance(field, str) or "://" in field:
            raise ValueError(f"Expected local {split} image directory.")
        path = (root / field).resolve()
        # Some Roboflow exports use ../train/images relative to the staging directory.
        if not path.exists() and field.startswith("../"):
            path = (root / field[3:]).resolve()
        if not path.is_dir() or path.name != "images":
            raise ValueError(f"Missing {split} images directory at {path}.")
        labels_dir = path.parent / "labels"
        if not any(
            (labels_dir / (image.stem + ".txt")).is_file()
            for image in path.iterdir()
            if image.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        ):
            raise ValueError(f"No labeled {split} examples. Check {labels_dir}.")
        result[split] = str(path)
    if result["train"] == result["val"]:
        raise ValueError("Use distinct train and validation sets split by game.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Local data.yaml")
    parser.add_argument("--task", choices=("people", "ball"), default="people")
    parser.add_argument("--weights", type=Path, default=Path("models/yolo26s.pt"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--size", type=int, default=960)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--check", action="store_true", help="Validate inputs and stop")
    args = parser.parse_args()
    if not args.weights.is_file() or args.weights.suffix != ".pt":
        parser.error("Use a trusted local .pt checkpoint or run make models.")
    if min(args.epochs, args.size, args.batch) < 1:
        parser.error("Epochs, size and batch must be positive.")
    try:
        data = validate_export(args.data, args.task)
    except (OSError, ValueError, yaml.YAMLError) as e:
        parser.error(str(e))
    if args.check:
        print(yaml.safe_dump(data))
        return
    local_runtime()
    from ultralytics import YOLO

    model = YOLO(str(args.weights.resolve()), task="detect")
    # Use a sanitized YAML so the training library cannot execute download hooks.
    with TemporaryDirectory() as temp:
        path = Path(temp) / "data.yaml"
        path.write_text(yaml.safe_dump(data), encoding="utf8")
        # The pinned training library checks a remote font even with plots disabled.
        font = PACKAGE / "assets/fonts/Inter.ttf"
        with patch("ultralytics.data.utils.check_font", return_value=font):
            model.train(
                data=str(path),
                device=device_name(),
                epochs=args.epochs,
                imgsz=args.size,
                batch=args.batch,
                seed=args.seed,
                deterministic=True,
                project=str(Path("runs").resolve()),
                name=args.task,
                workers=0,
                amp=False,
                plots=False,
                cache=False,
            )
        destination = Path(model.trainer.save_dir)
        (destination / "local-data.yaml").write_text(yaml.safe_dump(data), encoding="utf8")
        print(destination / "weights/best.pt")


if __name__ == "__main__":
    main()
