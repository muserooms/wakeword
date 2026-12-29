"""Makes speech with two published Piper voices, run directly: 904 English speakers and one Japanese."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import onnxruntime

from . import kana, sound


def session(path: Path, threads: int = 0) -> onnxruntime.InferenceSession:
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = threads
    options.log_severity_level = 3
    return onnxruntime.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


SPEED = (1.0, 2.0)  # How long each sound is made; at 1 both voices speak faster than people call a name.


class Voice:
    def __init__(self, model: Path, settings: Path, japanese: bool):
        self.settings = json.loads(settings.read_text())
        self.net = session(model)
        self.japanese = japanese
        self.ids = self.settings["phoneme_id_map"]

    @property
    def speakers(self) -> int:
        return self.settings["num_speakers"]

    def say(self, phrase: list[list[kana.Mora]], speaker: int, rng: random.Random) -> np.ndarray:
        sounds = (kana.japanese_sounds if self.japanese else kana.english_sounds)(phrase, rng)
        numbers = self.ids["^"] + self.ids["_"]
        for s in sounds:
            numbers = numbers + self.ids[s] + self.ids["_"]
        numbers = numbers + self.ids["$"]
        feed = {
            "input": np.array([numbers], np.int64),
            "input_lengths": np.array([len(numbers)], np.int64),
            "scales": np.array([rng.uniform(0.3, 0.8), rng.uniform(*SPEED), rng.uniform(0.3, 0.9)], np.float32),
        }
        if self.speakers > 1:
            feed["sid"] = np.array([speaker], np.int64)
        audio = self.net.run(None, feed)[0].squeeze() * sound.FULL
        # The one Japanese voice is moved further, to stand for more people.
        bend = rng.uniform(0.75, 1.3) if self.japanese else rng.uniform(0.92, 1.12)
        return sound.trimmed(sound.resample(audio, self.settings["audio"]["sample_rate"] / sound.RATE * bend))


class Voices:
    """Both voices. The speakers kept for checking are never used for training."""
    KEPT = 100

    def __init__(self, folder: Path):
        self.many = Voice(folder / "many.onnx", folder / "many.json", japanese=False)
        self.one = Voice(folder / "japanese.onnx", folder / "japanese.json", japanese=True)

    def say(self, phrase: list[list[kana.Mora]], rng: random.Random, checking: bool = False) -> np.ndarray:
        if not checking and rng.random() < 0.4:
            return self.one.say(phrase, 0, rng)
        first_kept = self.many.speakers - self.KEPT
        speaker = rng.randrange(first_kept, self.many.speakers) if checking else rng.randrange(first_kept)
        return self.many.say(phrase, speaker, rng)
