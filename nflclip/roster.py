"""Optional user-supplied track identities. Never equate track IDs with jersey numbers."""

import csv
import io
import re


def parse_roster(data: bytes) -> dict[str, str]:
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    if not reader.fieldnames or not {"track_id", "name"} <= set(reader.fieldnames):
        raise ValueError("Roster needs track_id and name columns.")
    names = {}
    for row in reader:
        tid = (row["track_id"] or "").strip()
        name = " ".join((row["name"] or "").split())
        if not re.fullmatch(r"\d{2,}-\d{2,}", tid) or tid in names or not 1 <= len(name) <= 48:
            raise ValueError(
                f"Invalid or duplicate track ID or name on roster row {reader.line_num}."
            )
        names[tid] = name
    return names


def distances(entries: list[str]) -> dict[int, float]:
    result = {}
    for entry in entries:
        try:
            shot, yards = entry.split("=")
            n, yd = int(shot), float(yards)
            if n < 1 or n in result or not 0 < yd <= 100:
                raise ValueError
            result[n] = yd
        except ValueError as err:
            raise ValueError(
                "Enter yards to go as SHOT=YARDS, e.g. 2=6. Use one entry per shot."
            ) from err
    return result
