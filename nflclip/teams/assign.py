"""Require track-level evidence for an official or team label."""

from typing import Literal

import numpy as np

from ..models import Media, Track
from ..settings import TrackingSettings
from ..track.associate import Chain
from ..track.smooth import positions
from .colors import Uniforms


def identify(
    chain: Chain,
    uniforms: Uniforms | None,
    segment: int,
    number: int,
    media: Media,
    cfg: TrackingSettings,
) -> Track:
    obs = [h.obs for h in chain.hits]
    scores = np.array([o.person.score for o in obs])
    signatures = np.array([o.look.signature for o in obs])
    median = np.median(signatures, axis=0)
    chroma = np.linalg.norm(median[1:3] - 128)
    pants_chroma = np.linalg.norm(median[7:9] - 128)
    boxes = np.array([o.person.box for o in obs])
    aspect = np.median((boxes[:, 2] - boxes[:, 0]) / (boxes[:, 3] - boxes[:, 1]))
    votes = float(np.mean([o.look.stripes >= cfg.stripe_threshold for o in obs]))
    kind: Literal["player", "referee", "unknown"] = "unknown"
    team: Literal["A", "B"] | None = None
    confidence = None
    explicit = obs[0].person.official is not None
    if explicit:
        votes = float(np.average([bool(o.person.official) for o in obs], weights=scores))
        official = votes > 0.5
    else:
        official = bool(
            votes >= cfg.stripe_fraction
            and chroma < cfg.max_official_chroma
            and median[6] < cfg.max_pants_lightness
            and pants_chroma < cfg.max_pants_chroma
            and aspect < cfg.max_official_aspect
        )
    quality = float(np.median(scores))
    if official:
        kind = "referee"
        quality = min(quality, votes)
    elif uniforms is not None:
        projections = uniforms.project(signatures)
        side = float(np.average(projections, weights=scores))
        if abs(side) >= cfg.team_margin:
            team = "A" if side < 0 else "B"
            kind = "player"
            confidence = round(abs(side), 4)
            quality = min(quality, float(np.mean(side * projections > 0)))
    if explicit and not official:
        kind = "player"
        quality = min(quality, 1 - votes)
    return Track(
        id=f"{segment:02d}-{number:02d}",
        segment=segment,
        kind=kind,
        kind_confidence=round(quality, 4) if kind != "unknown" else 0,
        team=team,
        team_confidence=confidence,
        positions=tuple(positions(chain, media, cfg)),
    )


def separate_kits(
    chains: list[Chain], uniforms: Uniforms | None, cfg: TrackingSettings
) -> list[Chain]:
    """Split one likely identity handoff when the two ends consistently disagree.

    Minimize signed kit disagreement over the two pieces. Retain the initial ID
    and append the new fragment. A temporary change with matching ends stays intact.
    """
    if uniforms is None:
        return chains
    out = chains.copy()
    k = cfg.identity_window
    for index, t in enumerate(chains):
        n = len(t.hits)
        if n < 2 * k or any(h.obs.person.official for h in t.hits):
            continue
        z = uniforms.project(np.array([h.obs.look.signature for h in t.hits]))
        start, end = z[:k].mean(), z[-k:].mean()
        if start * end >= 0 or min(abs(start), abs(end)) < cfg.identity_margin:
            continue
        agreement = np.sign(start) * np.cumsum(z)
        split = k + int(np.argmax(agreement[k - 1 : n - k]))
        left, right = t.hits[:split], t.hits[split:]
        out[index] = Chain(left, np.array(left[-1].obs.person.box), left[-1].obs.look.signature)
        out.append(Chain(right, t.box, t.signature))
    return out
