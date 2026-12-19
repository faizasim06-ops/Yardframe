"""Check reported time to throw against event timestamps, using only the standard library."""

import json
import sys
from pathlib import Path


def throws(report):
    summaries = {s["segment"]: s["summary"] for s in report["metrics"]["shots"]}
    for shot in report["ball"]["shots"]:
        segment = shot["segment"]
        summary = summaries.get(segment, {})
        timing = summary.get("time_to_throw_s")
        if not timing:
            continue
        times = {(e["kind"], e["frame"]): e["seconds"] for e in shot["events"]}
        start, end = timing["start_frame"], timing["frame"]
        seconds = times["release", end] - times["snap", start]
        # Event timestamps and metric values have different rounding precision.
        if abs(seconds - timing["value"]) > 0.0001:
            raise ValueError(f"Shot {segment}: inconsistent timing")
        separation = summary.get("target_separation_at_catch_yd")
        gap = f"{separation['value']:.2f} yd" if separation else "unavailable"
        yield f"Shot {segment:02} | {start} to {end} | {seconds:.2f} s | separation at catch: {gap}"


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("two-throws.json")
    rows = list(throws(json.loads(path.read_text())))
    print("\n".join(rows) or "No measured throws in this report.")
