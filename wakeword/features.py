"""What the wake word is recognised from: 96 numbers for every 80 ms, worked out exactly as on the device."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import mel
from .voices import session

STEP = 1_280     # 80 ms
OVERLAP = 480    # the 30 ms before each step
PER_STEP, SEEN = 8, 76  # mel frames in a step, and in one picture
SIZE = 96        # numbers per step
STEPS = 16       # steps the word is looked for in
WARM = 9         # steps before the first full picture
SPAN = STEPS + WARM


class Features:
    def __init__(self, folder: Path):
        self.embedding = session(folder / "embedding.onnx")
        self.embedding_in = self.embedding.get_inputs()[0].name

    def of(self, audio: np.ndarray, batch: int = 256) -> np.ndarray:
        """[steps - WARM, SIZE] for the audio, which should have OVERLAP + STEP * steps samples."""
        steps = (len(audio) - OVERLAP) // STEP
        if steps <= WARM:
            return np.empty((0, SIZE), np.float32)
        pieces = np.lib.stride_tricks.sliding_window_view(audio, OVERLAP + STEP)[::STEP][:steps].astype(np.float32)
        mels = np.concatenate([mel.frames(pieces[i:i + batch]) for i in range(0, steps, batch)]).reshape(-1, mel.BANDS)
        # The picture at step n is the last SEEN frames up to it.
        seen = np.lib.stride_tricks.sliding_window_view(mels, SEEN, axis=0)[SPAN_START::PER_STEP].transpose(0, 2, 1)[..., None]
        return np.concatenate([
            np.asarray(self.embedding.run(None, {self.embedding_in: seen[i:i + batch].astype(np.float32)})[0]).reshape(-1, SIZE)
            for i in range(0, len(seen), batch)
        ])


# The first picture ends at the end of step WARM + 1.
SPAN_START = (WARM + 1) * PER_STEP - SEEN


def windows(features: np.ndarray) -> np.ndarray:
    """Every run of STEPS steps, flat: [runs, STEPS * SIZE]."""
    if len(features) < STEPS:
        return np.empty((0, STEPS * SIZE), np.float32)
    return np.lib.stride_tricks.sliding_window_view(features, STEPS, axis=0).transpose(0, 2, 1).reshape(-1, STEPS * SIZE)
