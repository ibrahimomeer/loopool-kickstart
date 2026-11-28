"""Ball identity over time: pool each ball's single-frame guesses, then assign identities globally.

One frame can mislead: a stripe showing only its white cap looks like the cue ball, a solid whose number faces
sideways looks a bit like a stripe. Two things fix that:

  1. EVIDENCE per track. Every frame's label adds its (confidence-weighted) vote for cue / eight / a colour,
     and for solid vs stripe. The largest white fraction the ball ever shows is kept: a clear band (white
     >= 30% of the ball) proves a stripe, while "solid" can only be inferred from a lack of white.
  2. GLOBAL ASSIGNMENT. Identities are unique: there is one cue ball, one of each number. The best
     one-to-one assignment of tracks to identities (Hungarian) settles ties that no single ball can: with
     two red balls on the table, the one that ever showed more white is the 11 and the other the 3. A ball
     whose best identity is already claimed by a better match falls to its next best.

Identities are ints: 0 = cue ball, 1-15 = the numbered balls (8 = the eight).
`hint()` adds outside evidence, such as "this ball was the first to move at a shot start, so it is the cue".
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .ballid import BALL_SETS, STRIPE_WHITE_SURE, BallLabel

CUE = 0
MIN_SCORE = 0.12  # below this a ball is left without an identity rather than given a bad one
HINT_WEIGHT = 2.0
BAND_FRAMES_SURE = 5
ELIMINATION_CONFIDENCE = 0.3  # an identity worked out by elimination is a deduction, not an observation
SOFT_STRIPE_WHITE = 0.2


def identities_for(game_type: str) -> list[int]:
    n = {"8-ball": 15, "9-ball": 9, "10-ball": 10}[game_type]
    return list(range(0, n + 1))


@dataclass
class Evidence:
    """What has been seen of one ball so far."""

    weight: float = 0.0
    cue_w: float = 0.0
    eight_w: float = 0.0
    solid_w: float = 0.0
    stripe_w: float = 0.0
    colour_w: dict[str, float] = field(default_factory=dict)
    white_max: float = 0.0  # the most white this (coloured) ball has ever shown
    band_frames: int = 0  # how many frames showed a clear white band (white >= 30% of the ball)
    hints: dict[int, float] = field(default_factory=dict)
    observations: int = 0

    def add(self, label: BallLabel | None) -> None:
        if label is None or label.kind == "unknown":
            return
        c = max(label.confidence, 0.05)
        self.weight += c
        self.observations += 1
        if label.kind == "cue":
            self.cue_w += c
        elif label.kind == "eight":
            self.eight_w += c
        else:
            if label.colour:
                self.colour_w[label.colour] = self.colour_w.get(label.colour, 0.0) + c
            if label.kind == "stripe":
                self.stripe_w += c
            else:
                self.solid_w += c
            self.white_max = max(self.white_max, label.white_fraction)
            if label.white_fraction >= STRIPE_WHITE_SURE:
                self.band_frames += 1

    def hint(self, identity: int, weight: float = HINT_WEIGHT) -> None:
        self.hints[identity] = self.hints.get(identity, 0.0) + weight

    def merge_from(self, other: Evidence) -> None:
        """Absorb another track's evidence (the same ball seen again after a gap)."""
        self.weight += other.weight
        self.cue_w += other.cue_w
        self.eight_w += other.eight_w
        self.solid_w += other.solid_w
        self.stripe_w += other.stripe_w
        for k, v in other.colour_w.items():
            self.colour_w[k] = self.colour_w.get(k, 0.0) + v
        self.white_max = max(self.white_max, other.white_max)
        self.band_frames += other.band_frames
        self.observations += other.observations
        for k, v in other.hints.items():
            self.hints[k] = self.hints.get(k, 0.0) + v

    def stripe_probability(self) -> float:
        if self.band_frames >= BAND_FRAMES_SURE:
            return (
                0.97  # a real band has been seen, over several frames (one frame can be a neighbour's colour)
            )
        total = self.solid_w + self.stripe_w
        if total <= 0:
            return 0.5
        # soft votes only: never as sure as seeing the band, and a solid can't be proved by absence of white
        p = 0.5 + 0.8 * (self.stripe_w / total - 0.5) * min(1.0, total / 3.0)
        if self.white_max < SOFT_STRIPE_WHITE:
            p = min(
                p, 0.6
            )  # a ball that never showed much white is at best weakly a stripe (a side-on band, say)
        return p


class IdentityBook:
    def __init__(self, identities: Iterable[int], ball_set: str = "standard"):
        self.identities = sorted(set(identities))
        palette = BALL_SETS[ball_set]
        self._colour_of: dict[int, str] = {}
        for colour, n in palette.items():
            self._colour_of[n] = colour
            self._colour_of[n + 8] = colour

    def score(self, ev: Evidence, ident: int) -> float:
        """How well the evidence fits an identity, 0..1 (plus any hint)."""
        hint = ev.hints.get(ident, 0.0)
        if ev.weight <= 0:
            return hint
        if ident == CUE:
            base = ev.cue_w / ev.weight
        elif ident == 8:
            base = ev.eight_w / ev.weight
        else:
            colour = self._colour_of.get(ident)
            if colour is None:
                return hint
            share = ev.colour_w.get(colour, 0.0) / ev.weight
            p_stripe = ev.stripe_probability()
            base = share * (p_stripe if ident > 8 else 1.0 - p_stripe)
        return base + hint

    def assign(
        self, evidence: dict[int, Evidence], absent: frozenset[int] | set[int] = frozenset()
    ) -> dict[int, tuple[int | None, float]]:
        """track id -> (identity or None, confidence 0..1). Identities are used at most once.

        Confidence is the assigned score, reduced when the track's second-best identity was nearly as good.

        `absent` lists identities known to be off the table (potted). If, after matching, exactly one ball has no
        identity and exactly one identity is unaccounted for, the ball must be that one: assigned by elimination
        with a low confidence. This resolves a ball that looks like another's twin (a stripe showing only its white
        cap looks like the cue ball) and so has no evidence of its own."""
        ids = list(evidence)
        if not ids:
            return {}
        S = np.array([[self.score(evidence[t], i) for i in self.identities] for t in ids])
        rows, cols = linear_sum_assignment(-S)
        out: dict[int, tuple[int | None, float]] = {t: (None, 0.0) for t in ids}
        for r, c in zip(rows, cols, strict=True):
            s = float(S[r, c])
            if s < MIN_SCORE:
                continue
            others = np.delete(S[r], c)
            runner_up = float(others.max()) if len(others) else 0.0
            margin = max(0.0, s - 0.5 * runner_up)
            out[ids[r]] = (self.identities[c], float(min(1.0, margin)))
        unknown = [t for t, (i, _) in out.items() if i is None and evidence[t].observations >= 3]
        free = [i for i in self.identities if i not in absent and i not in {v[0] for v in out.values()}]
        if len(unknown) == 1 and len(free) == 1:
            out[unknown[0]] = (free[0], ELIMINATION_CONFIDENCE)
        return out
