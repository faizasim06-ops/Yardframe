"""Turn reviewed football centers in the private sample clips into local YOLO crops."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

LABELS = Path(__file__).parent / "labels/football.csv"


def prepare(root: Path, dest: Path, labels: Path = LABELS, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    samples = defaultdict(dict)
    with labels.open(encoding="utf8") as fh:
        for row in csv.DictReader(fh):
            split = row["split"]
            if split not in {"train", "val"} or Path(row["source"]).name != row["source"]:
                raise ValueError("Expected a local filename and train or val split")
            name = row["source"]
            i = int(row["frame"])
            if i in samples[name]:
                raise ValueError("Duplicate annotation")
            samples[name][i] = (split, *(int(row[k]) for k in ("x", "y", "width", "height")))
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Supply a new or empty export folder.")
    for split in ["train", "val"]:
        for directory in ("images", "labels"):
            (dest / split / directory).mkdir(exist_ok=True, parents=True)
    for name, frames in samples.items():
        if len({v[0] for v in frames.values()}) != 1:
            raise ValueError("Keep entire plays in a single split")
        source = cv2.VideoCapture(str(root / name))
        if not source.isOpened():
            raise ValueError(f"Cannot read {root / name}")
        for i, (split, x, y, w, h) in sorted(frames.items()):
            while source.get(cv2.CAP_PROP_POS_FRAMES) < i:
                if not source.grab():
                    raise ValueError("Missing labeled frame")
            ok, img = source.read()
            if not ok or not (w < x < img.shape[1] - w and h < y < img.shape[0] - h):
                raise ValueError(f"Check annotation for {name} at frame {i}")
            # Maintain native ball scale. Include grass, hash marks and crowded areas as negatives.
            size = int(rng.integers(268, 435)) if split == "train" else 360
            for negative in range(1 + int(i % 2 == 0)):
                if negative:
                    for _ in range(40):
                        left = int(rng.integers(0, img.shape[1] - size))
                        top = int(rng.integers(0, img.shape[0] - size))
                        if not (left - w < x < left + size + w and top - h < y < top + size + h):
                            break
                    else:
                        continue
                    text = ""
                else:
                    left = int(np.clip(x - rng.integers(48, size - 48), 0, img.shape[1] - size))
                    top = int(np.clip(y - rng.integers(48, size - 48), 0, img.shape[0] - size))
                    text = (
                        f"0 {(x - left) / size:.6f} {(y - top) / size:.6f} "
                        f"{w / size:.6f} {h / size:.6f}\n"
                    )
                stem = f"{Path(name).stem}_{i:05}_{negative}"
                target = dest / split
                if not cv2.imwrite(
                    str(target / "images" / (stem + ".jpg")),
                    img[top : top + size, left : left + size],
                ):
                    raise OSError("Cannot save training crop")
                (target / "labels" / (stem + ".txt")).write_text(text)
        source.release()
    cfg = {"names": ["football"], "train": "train/images", "val": "val/images"}
    (dest / "data.yaml").write_text(yaml.safe_dump(cfg))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--labels", type=Path, default=LABELS)
    args = parser.parse_args()
    prepare(args.source, args.dest, args.labels)
