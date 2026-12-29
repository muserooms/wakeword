"""The spectrogram the embedding model was trained on: 32 mel bands from 60 to 3800 Hz, in dB, 8 frames for 80 ms.

The app has the same sums in voice/MelBands.kt; tests/mel.json holds numbers both are checked with.
"""
from __future__ import annotations

import numpy as np

RATE, WINDOW, HOP, SPAN = 16_000, 400, 160, 512
BANDS, LOW, HIGH = 32, 60.0, 3_800.0
FLOOR, RANGE = 1e-10, 80.0


def _to_mel(hz):
    """Slaney's scale: even steps up to 1000 Hz, growing ones above."""
    hz = np.asarray(hz, float)
    return np.where(hz < 1000, hz * 3 / 200, 15 + np.log(np.maximum(hz, 1) / 1000) * 27 / np.log(6.4))


def _to_hz(mel):
    mel = np.asarray(mel, float)
    return np.where(mel < 15, mel * 200 / 3, 1000 * np.exp((mel - 15) * np.log(6.4) / 27))


def filters() -> np.ndarray:
    """[SPAN / 2 + 1, BANDS]: a triangle for each band, all of the same area."""
    edges = _to_hz(np.linspace(_to_mel(LOW), _to_mel(HIGH), BANDS + 2))
    hz = np.arange(SPAN // 2 + 1) * RATE / SPAN
    up = (hz[:, None] - edges[:-2]) / (edges[1:-1] - edges[:-2])
    down = (edges[2:] - hz[:, None]) / (edges[2:] - edges[1:-1])
    return np.maximum(0, np.minimum(up, down)) * 2 / (edges[2:] - edges[:-2])


def window() -> np.ndarray:
    side = (SPAN - WINDOW) // 2
    return np.pad(0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WINDOW) / WINDOW), side)


def frames(pieces: np.ndarray) -> np.ndarray:
    """[pieces, frames, BANDS] of [pieces, samples], scaled as the embedding model wants it."""
    cut = np.lib.stride_tricks.sliding_window_view(pieces, SPAN, axis=1)[:, ::HOP]
    power = np.abs(np.fft.rfft(cut * window(), axis=2)) ** 2
    db = 10 * np.log10(np.maximum(power @ filters(), FLOOR))
    # Each piece on its own: nothing lies more than RANGE below its loudest number.
    db = np.maximum(db, db.max((1, 2), keepdims=True) - RANGE)
    return (db / 10 + 2).astype(np.float32)
