"""Finds where the word ends in a sentence that begins with it, by laying recordings of the word alone over it."""
from __future__ import annotations

import numpy as np

from . import mel

LATE = 20  # frames of 10 ms the word may begin after the sentence does


def word_end(sentence: np.ndarray, words: list[np.ndarray]) -> int:
    """The sample after the word. Both without silence at the ends."""
    long = _frames(sentence)
    return min(len(sentence), int(np.median([_end(_frames(w), long) for w in words]) * mel.HOP) + mel.SPAN // 2)


def _frames(x: np.ndarray) -> np.ndarray:
    """The shape of each frame's spectrum, and a little of its loudness."""
    x = np.pad(x, (0, max(0, mel.SPAN - len(x))))
    db = mel.frames(x[None])[0]
    level = db.mean(1, keepdims=True)
    return np.concatenate([db - level, (level - level.max()) * 2], 1)


def _end(word: np.ndarray, long: np.ndarray) -> int:
    """The frame of [long] that the last of [word] fits best, with each said at half to twice the speed of the other."""
    far = np.sqrt(((word[:, None] - long[None]) ** 2).sum(2))
    cost = np.full((len(word), len(long) + 2), np.inf)  # two columns more, for the steps from before the start
    cost[0, 2:2 + LATE] = far[0, :LATE]
    for i in range(1, len(word)):
        before = np.minimum(cost[i - 1, 1:-1], cost[i - 1, :-2])
        if i > 1:
            before = np.minimum(before, cost[i - 2, 1:-1] + far[i - 1])
        cost[i, 2:] = far[i] + before
    if not np.isfinite(cost[-1]).any():
        return len(long)
    return int(np.argmin(cost[-1])) - 2 + 1
