"""How well it works: how often the owner is heard, how often others are, and false wakes in other sound."""
from __future__ import annotations

import numpy as np

IN_A_ROW = 2      # It wakes when this many scores in a row are high enough.
QUIET_AFTER = 25  # steps (2 s) before it can wake again
# What each sensitivity asks for at least; more when the checks need it.
LEVELS = {"low": 0.95, "default": 0.8, "high": 0.5}
OTHERS = 0.01  # the share of other people's voices that may get in


def held(scores: np.ndarray) -> np.ndarray:
    """The lowest of each IN_A_ROW scores: what a threshold is compared with."""
    if len(scores) < IN_A_ROW:
        return np.empty(0)
    return np.lib.stride_tricks.sliding_window_view(scores, IN_A_ROW).min(1)


def wakes(scores: np.ndarray, threshold: float) -> int:
    count, free_at = 0, 0
    for i in np.flatnonzero(held(scores) >= threshold):
        if i >= free_at:
            count, free_at = count + 1, i + QUIET_AFTER
    return count


def thresholds(runs: list[np.ndarray], others: list[np.ndarray]) -> dict[str, float]:
    """For each sensitivity the lowest threshold without a false wake in [runs] that keeps [others] out."""
    steps = np.round(np.concatenate([np.arange(0.5, 0.95, 0.01), np.arange(0.95, 0.9995, 0.002)]), 4)
    safe = next((float(t) for t in steps if not any(wakes(r, t) for r in runs) and taken(others, t) <= OTHERS), float(steps[-1]))
    return {level: max(least, safe) for level, least in LEVELS.items()}


def taken(clips: list[np.ndarray], threshold: float) -> float:
    return sum(bool(len(h := held(c)) and h.max() >= threshold) for c in clips) / max(1, len(clips))


def problems(report: dict) -> list[str]:
    """Why the owner should not use this model; empty when it is good."""
    taken = report["taken"]["default"]
    found = []
    if taken["owner"] < 0.9 or taken.get("owner_going_on", 1) < 0.7:
        found.append("It misses the owner too often. Record again in a quiet room, at the usual speed.")
    if taken["others"] > 0.02 or taken["others_near"] > 0.05 or taken.get("owner_other_words", 0) > 0.1:
        found.append("It takes other people or other words. Choose a longer or rarer phrase.")
    if report["false_wakes_per_hour"]["default"] > 1:
        found.append("It wakes by mistake in ordinary talk. Choose a longer or rarer phrase.")
    return found
