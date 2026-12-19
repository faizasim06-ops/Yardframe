"""Recover faint forward flights over turf after stronger evidence runs out."""

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from ..field.geometry import project
from ..frames import ImageArray, Progress, frames, oriented
from ..models import BallShot, Media, PlayEvent
from .observe import Hit, blocked
from .scene import Sample, Scene
from .trajectory import Arc, fit_arc


def spots(sc: Scene, i: int, images: dict[int, ImageArray], a: int, b: int) -> list[Sample]:
    """Require contrast against both aligned neighbors and the local field."""
    if sc.links[a] != sc.links[b]:
        return []
    cfg = sc.cfg.wide_flight
    image = images[i]
    green = cv2.extractChannel(image, 1)
    height, width = green.shape
    adjacent = [
        cv2.warpAffine(
            cv2.extractChannel(images[t], 1), (sc.camera[i] @ sc.inverse[t])[:2], (width, height)
        )
        for t in (a, b)
    ]
    radius = max(4, round(sc.short * sc.cfg.max_diameter / 4))
    size = 2 * radius + 1
    baseline = cv2.min(cv2.min(*adjacent), cv2.blur(green, (size, size)))
    signal = cv2.GaussianBlur(cv2.subtract(baseline, green), (5, 5), 1)
    _, mask = cv2.threshold(signal, cfg.contrast, 255, cv2.THRESH_BINARY)
    found = []
    scale = float(np.linalg.norm(sc.inverse[i][0, :2]))
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 3 or max(w, h) > 2 * radius or cv2.contourArea(c) < 0.18 * w * h:
            continue
        cx, cy = x + w // 2, y + h // 2
        if min(cx, cy, width - cx, height - cy) < radius or blocked(cx, cy, sc.shot.graphics_px):
            continue
        if any(
            left - 1 <= cx <= r + 1 and t - 1 <= cy <= bottom + 1
            for p in sc.people[i].values()
            for left, t, r, bottom in (p.box_px,)
        ):
            continue
        roi = image[cy - radius : cy + radius, cx - radius : cx + radius]
        blue, g, red = roi.mean(axis=(0, 1))
        if (
            g - max(blue, red) < cfg.turf_margin
            or cv2.meanStdDev(roi[:, :, 1])[1][0, 0] > cfg.max_spread
        ):
            continue
        peak = float(signal[y : y + h, x : x + w].max())
        d = float(np.sqrt(w * h))
        hit = Hit(x=cx, y=cy, diameter=d, score=min(0.5, peak / (cfg.contrast * 6)))
        xy = project(sc.inverse[i], np.array([cx, cy]))
        found.append(Sample(i, sc.times[i], hit, xy, d * scale, True, sc.links[i]))
    return sorted(found, key=lambda s: s.hit.score, reverse=True)[: cfg.candidates]


def forward_arc(sc: Scene, passer: str, samples: list[Sample]) -> Arc | None:
    """Seed near the passer, require independent early and late support, reject rival paths."""
    cfg = sc.cfg.wide_flight
    direction = sc.formation.direction_x if sc.formation else None
    if not direction or not sc.team or passer not in sc.tracks or sc.tracks[passer].team != sc.team:
        return None
    best: Arc | None = None
    for k, start in enumerate(samples):
        player = sc.people[start.i].get(passer)
        if not player:
            continue
        near = sc.torso(start.i, start.hit.x, start.hit.y)
        if near[0][1] != passer or near[0][0] > sc.cfg.catch_reach:
            continue
        height = (player.box_px[3] - player.box_px[1]) * float(
            np.linalg.norm(sc.inverse[start.i][0, :2])
        )
        if height <= 0:
            continue
        pool = []
        for index_in_pool in range(k, len(samples)):
            p = samples[index_in_pool]
            dt = p.time - start.time
            if p.link != start.link or dt > cfg.search_s:
                break
            distance = direction * (p.xy[0] - start.xy[0])
            if (
                cfg.min_speed * dt - cfg.tolerance
                <= distance / height
                <= cfg.max_speed * dt + cfg.tolerance
                and 0.04 * height <= p.diameter <= 0.2 * height
            ):
                pool.append(p)
        if len(pool) < cfg.min_samples or pool[0] is not start:
            continue
        time = np.array([p.time - start.time for p in pool])
        design = np.column_stack((np.ones_like(time), time, time**2))
        xy = np.array([p.xy for p in pool])
        early = np.flatnonzero((time >= cfg.launch_window_s / 2) & (time <= cfg.launch_window_s))
        late = np.flatnonzero((time >= cfg.min_duration_s) & (time <= cfg.support_window_s))
        for j in early:
            for end in late:
                seed = [0, j, end]
                if time[end] <= time[j]:
                    continue
                fit = np.linalg.solve(design[seed], xy[seed])
                # Image y increases down. Require a forward, curving trajectory.
                if not (fit[2, 1] > 0 and direction * fit[1, 0] > 0):
                    continue
                err = np.linalg.norm(design @ fit - xy, axis=1)
                good = np.flatnonzero(err <= height * cfg.tolerance)
                if len(good) < cfg.min_samples:
                    continue
                chosen: dict[int, int] = {}
                for index in good:
                    frame = pool[index].i
                    if frame not in chosen or err[index] < err[chosen[frame]]:
                        chosen[frame] = int(index)
                points = [pool[u] for u in chosen.values()]
                if len(points) < max(
                    cfg.min_samples, cfg.min_coverage * (points[-1].i - start.i + 1)
                ):
                    continue
                arc = fit_arc(sc, points, motion_only=True)
                if (
                    arc is None
                    or arc.fit[2, 1] <= 0
                    or direction * (arc.fit[1, 0] + 2 * time[good[-1]] * arc.fit[2, 0]) <= 0
                ):
                    continue
                if best:
                    overlap = {
                        p.i for p in best.anchors if p.i in chosen and pool[chosen[p.i]] is p
                    }
                    if len(overlap) < cfg.min_samples // 2:
                        return None
                    if (len(points), -arc.rmse) <= (len(best.anchors), -best.rmse):
                        continue
                best = arc
    return best


def recover(sc: Scene, play: BallShot, passer: str, samples: list[Sample]) -> BallShot:
    arc = forward_arc(sc, passer, samples)
    if (
        not arc
        or any(p.frame >= arc.start for p in play.positions)
        or any(owner.frame >= arc.start for owner in play.possession)
    ):
        return play
    event = PlayEvent(
        kind="release",
        frame=arc.start,
        seconds=round(sc.times[arc.start], 5),
        since_snap=round(sc.times[arc.start] - sc.times[play.events[0].frame], 5),
        track_id=passer,
        confidence=arc.confidence,
        inferred=True,
        evidence="Release inferred from a forward arc near the likely QB.",
    )
    return play.model_copy(
        update={
            "events": (*play.events, event),
            "positions": (*play.positions, *arc.points(sc, "flight")),
            "reason": "Release inferred from motion. Pass outcome unconfirmed.",
        }
    )


def search(
    path: Path,
    media: Media,
    jobs: dict[int, tuple[Scene, str]],
    shots: list[BallShot],
    progress: Progress,
) -> None:
    """One extra decode for unresolved shots only. Keep a sliding window within each cut."""
    wanted = {}
    for key, (sc, _) in jobs.items():
        snap = shots[key].events[0].frame
        for i, t in sc.times.items():
            if sc.cfg.min_flight_seconds <= t - sc.times[snap] <= sc.cfg.max_play_seconds:
                wanted[i] = key
    if not wanted:
        return
    queue: deque[int] = deque()
    images: dict[int, ImageArray] = {}
    samples: dict[int, list[Sample]] = {k: [] for k in jobs}
    last = max(wanted)
    for i, raw in frames(path, media):
        if i > last:
            break
        if i not in wanted:
            continue
        key = wanted[i]
        sc, _ = jobs[key]
        if queue and wanted[queue[-1]] != key:
            queue.clear()
            images.clear()
        lag = sc.cfg.wide_flight.lag_s
        images[i] = oriented(
            np.asarray(raw.to_ndarray(format="bgr24"), dtype=np.uint8), media.rotation
        )
        queue.append(i)
        offset = max(1, round(lag * float(media.average_fps)))
        while len(queue) > 2 * offset + 1:
            del images[queue.popleft()]
        if len(queue) < 2 * offset + 1:
            continue
        j = queue[offset]
        if sc.times[i] - sc.times[queue[0]] <= 3 * lag:
            samples[key].extend(spots(sc, j, images, queue[0], i))
        progress("Wide flight search", i + 1, last + 1)
    for key, (sc, passer) in jobs.items():
        shots[key] = recover(sc, shots[key], passer, samples[key])
