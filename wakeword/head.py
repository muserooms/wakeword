"""The small network on top of the features: one hidden layer, trained with plain numpy."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HIDDEN = 48
BLOCKS = ("mean", "scale", "w1", "b1", "w2", "b2")


@dataclass
class Head:
    mean: np.ndarray   # [inputs]
    scale: np.ndarray  # [inputs], 1 / deviation
    w1: np.ndarray     # [inputs, HIDDEN]
    b1: np.ndarray
    w2: np.ndarray     # [HIDDEN, 1]
    b2: np.ndarray

    @classmethod
    def fresh(cls, sample: np.ndarray, rng: np.random.Generator) -> "Head":
        n = sample.shape[1]
        return cls(
            sample.mean(0).astype(np.float32), (1 / (sample.std(0) + 1e-3)).astype(np.float32),
            (rng.standard_normal((n, HIDDEN)) * np.sqrt(2 / n)).astype(np.float32), np.zeros(HIDDEN, np.float32),
            (rng.standard_normal((HIDDEN, 1)) * np.sqrt(1 / HIDDEN)).astype(np.float32), np.zeros(1, np.float32),
        )

    def scores(self, x: np.ndarray) -> np.ndarray:
        hidden = np.maximum(((x - self.mean) * self.scale) @ self.w1 + self.b1, 0)
        return _sigmoid((hidden @ self.w2 + self.b2)[:, 0])

    def blocks(self) -> dict[str, bytes]:
        return {name: getattr(self, name).astype("<f4").tobytes() for name in BLOCKS}

    @classmethod
    def from_blocks(cls, blocks: dict[str, bytes]) -> "Head":
        a = {name: np.frombuffer(blocks[name], "<f4") for name in BLOCKS}
        n, hidden = len(a["mean"]), len(a["b1"])
        return cls(a["mean"], a["scale"], a["w1"].reshape(n, hidden), a["b1"], a["w2"].reshape(hidden, 1), a["b2"])


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))


class Trainer:
    """Adam on the cross entropy, with parts of the input left out at random so no single number decides."""

    def __init__(self, head: Head, rng: np.random.Generator, rate: float = 1e-3, decay: float = 1e-3, leave_out: float = 0.3):
        self.head, self.rng, self.rate, self.decay, self.leave_out = head, rng, rate, decay, leave_out
        self.names = ("w1", "b1", "w2", "b2")
        self.m = {k: np.zeros_like(getattr(head, k)) for k in self.names}
        self.v = {k: np.zeros_like(getattr(head, k)) for k in self.names}
        self.step = 0

    def learn(self, x: np.ndarray, y: np.ndarray, rate: float | None = None) -> float:
        h = self.head
        keep = 1 - self.leave_out
        x = (x - h.mean) * h.scale * (self.rng.random(x.shape, np.float32) < keep) / keep
        z = x @ h.w1 + h.b1
        hidden = np.maximum(z, 0)
        p = _sigmoid((hidden @ h.w2 + h.b2)[:, 0])
        error = ((p - y) / len(y))[:, None].astype(np.float32)
        back = (error @ h.w2.T) * (z > 0)
        slopes = {"w1": x.T @ back, "b1": back.sum(0), "w2": hidden.T @ error, "b2": error.sum(0)}
        self.step += 1
        for k in self.names:
            g = slopes[k]
            self.m[k] += 0.1 * (g - self.m[k])
            self.v[k] += 0.001 * (g * g - self.v[k])
            w = getattr(h, k)
            if k[0] == "w":
                w *= 1 - (rate or self.rate) * self.decay
            w -= ((rate or self.rate) * (self.m[k] / (1 - 0.9**self.step)) / (np.sqrt(self.v[k] / (1 - 0.999**self.step)) + 1e-8)).astype(np.float32)
        return float(-np.mean(y * np.log(p + 1e-7) + (1 - y) * np.log(1 - p + 1e-7)))


class Negatives:
    """Windows over long features, cut out when they are needed: all at once they would fill the memory."""

    def __init__(self, runs: list[np.ndarray], steps: int):
        runs = [r for r in runs if len(r) >= steps]
        self.steps = steps
        self.all = np.concatenate(runs)
        starts, at = [], 0
        for r in runs:
            starts.append(np.arange(at, at + len(r) - steps + 1))
            at += len(r)
        self.starts = np.concatenate(starts)

    def __len__(self) -> int:
        return len(self.starts)

    def at(self, which: np.ndarray) -> np.ndarray:
        return self.all[self.starts[which][:, None] + np.arange(self.steps)].reshape(len(which), -1)

    def scores(self, head: Head, batch: int = 4096) -> np.ndarray:
        return np.concatenate([head.scores(self.at(np.arange(i, min(i + batch, len(self))))) for i in range(0, len(self), batch)])


def train(yes: np.ndarray, near: list[np.ndarray], no: Negatives, rng: np.random.Generator, steps: int = 4000, tell=print) -> Head:
    """[near] are kinds of sound easily taken for the word; each kind is shown equally often."""
    head = Head.fresh(np.concatenate([yes[rng.integers(len(yes), size=4000)], no.at(rng.integers(len(no), size=8000))]), rng)
    trainer = Trainer(head, rng)
    hard = rng.integers(len(no), size=2000)
    near = [n for n in near if len(n)]
    share = 288 // max(1, len(near))
    for step in range(steps):
        if step and step % 500 == 0:
            # What it gets most wrong now is shown more often from here on.
            scores = no.scores(head)
            hard = np.argsort(scores)[-2000:]
            tell(f"  step {step}: {np.mean(scores > 0.5) * 100:.3f}% of the other sound taken, {np.mean(head.scores(yes) > 0.5) * 100:.1f}% of the owner")
        x = np.concatenate([
            yes[rng.integers(len(yes), size=256)], *(n[rng.integers(len(n), size=share)] for n in near),
            no.at(rng.integers(len(no), size=384)), no.at(hard[rng.integers(len(hard), size=192)]),
        ])
        y = np.zeros(len(x), np.float32)
        y[:256] = 1
        trainer.learn(x, y, rate=1e-3 * (1 - 0.95 * step / steps))
    return head
