"""The training from start to end: the owner saying the word is right, everything else is wrong, also the word from others.

What takes long keeps its result, so a run that was stopped goes on where it was.
"""
from __future__ import annotations

import hashlib
import json
import random
import time
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path

import numpy as np

from . import align, check, head, kana, materials, modelfile, sound
from .features import OVERLAP, SIZE, SPAN, STEP, STEPS, Features, windows
from .voices import Voices

VERSION = 1
AFTER = 3   # steps of sound after the word, so it is also learned a little late
CLIP = OVERLAP + STEP * (SPAN + AFTER)
FOLDS = 5
LEAST = 8   # recordings of the word
HEARD = 1000  # in how many ways the recordings are heard, in all


@dataclass
class Course:
    phrase: str           # as shown, e.g. ねえミューズ
    reading: str          # kana, with spaces between words
    owner: Path           # WAV recordings of the owner saying the word
    sentences: Path | None  # of the owner going on after it in one breath
    talk: Path | None     # and of the owner saying other things
    materials: Path
    work: Path
    out: Path
    voices: int = 2000    # how often others say the word
    reject: list[str] = field(default_factory=list)
    seed: int = 1

    def __post_init__(self) -> None:
        self.moras = kana.words(self.reading)
        self.wrong = [kana.words(r) for r in self.reject]
        self.wrong += [w for w in kana.near_misses(self.moras, 40, random.Random(self.seed)) if w not in self.wrong]
        alone = [sound.spoken(x) for x in _recordings(self.owner)]
        self.other_said = [Said(x, len(x)) for x in map(sound.spoken, _recordings(self.talk))] if self.talk else []
        if len(alone) < LEAST:
            raise ValueError(f"{LEAST} or more recordings of the word are needed; there are {len(alone)}.")
        going_on = [sound.spoken(x) for x in _recordings(self.sentences)] if self.sentences else []
        self.said = [Said(x, len(x)) for x in alone] + [Said(x, align.word_end(x, alone), True) for x in going_on]
        key = json.dumps([VERSION, self.reading, self.voices, self.reject, self.seed])
        self.kept = self.work / hashlib.sha256(key.encode()).hexdigest()[:12]

    def run(self) -> dict:
        materials.fetch(self.materials)
        self.kept.mkdir(parents=True, exist_ok=True)
        # The same for every owner, so kept. The owner's voice never is.
        sounds = Sounds(
            others=self._step("others", lambda: self._spoken(1, self.voices, lambda r: self.moras)),
            near=self._step("near", lambda: self._spoken(2, self.voices // 2, lambda r: r.choice(self.wrong))),
            room=_runs(self._step("room", lambda: self._listen("talk-train.tar.gz", checking=False))),
        )
        unheard = Sounds(
            others=self._step("check-others", lambda: self._spoken(11, 300, lambda r: self.moras, checking=True)),
            near=self._step("check-near", lambda: self._spoken(12, 200, lambda r: r.choice(self.wrong), checking=True)),
            room=_runs(self._step("check-room", lambda: self._listen("talk-check.tar.gz", checking=True))),
        )
        self.features, self.noises, self.speech = Features(self.materials), self._noise(checking=False), self._speech()
        report = self._check(sounds, unheard)
        print("Training with all recordings", flush=True)
        trained = self._train(sounds, self.said, self.other_said, self.seed)
        self._save(trained, report)
        return report

    def _step(self, name: str, make) -> np.ndarray:
        path = self.kept / f"{name}.npy"
        if not path.exists():
            began = time.monotonic()
            print(f"Making '{name}'", flush=True)
            part = self.kept / f"{name}.part.npy"
            np.save(part, make())
            part.rename(path)
            print(f"  {time.monotonic() - began:.0f} s", flush=True)
        return np.load(path)

    # The owner

    def _train(self, sounds: "Sounds", said: list["Said"], other_said: list["Said"], seed: int, tell=print) -> head.Head:
        rng = np.random.default_rng([self.seed, 5, seed])
        yes = _flat(self._heard(said, HEARD // len(said), rng))
        near = [_flat(sounds.others), _flat(sounds.near)]
        if other_said:
            near.append(_flat(self._heard(other_said, HEARD // 2 // len(other_said), rng)))
        return head.train(yes, near, head.Negatives(sounds.room, STEPS), rng, tell=tell)

    def _heard(self, clips: list["Said"], times: int, rng: np.random.Generator, snr=(5, 30)) -> np.ndarray:
        return np.stack([
            self.features.of(sound.as_heard(self._in_talk(_placed(c.sound, rng, c.end), rng, c.goes_on), self.noises, rng, snr)) for c in clips for _ in range(times)
        ])

    def _in_talk(self, clip: np.ndarray, rng: np.random.Generator, goes_on: bool) -> np.ndarray:
        """Often the word does not stand alone: "ねえミューズ、次の曲"."""
        if goes_on or rng.random() < 0.5:
            return clip
        loud = np.flatnonzero(clip)
        start = loud[-1] + int(rng.uniform(0, 0.25) * sound.RATE)
        rest = self.speech[rng.integers(len(self.speech))]
        rest = rest[: max(0, len(clip) - start)]
        clip = clip.copy()
        clip[start:start + len(rest)] += rest / sound.rms(rest) * sound.rms(sound.trimmed(clip)) if len(rest) else 0
        return clip

    # The others

    def _speech(self) -> list[np.ndarray]:
        """Beginnings of sentences, to follow the word."""
        return [sound.trimmed(x)[:sound.RATE] for x in islice(sound.in_tar(self.materials / "talk-train.tar.gz"), 40)]

    def _noise(self, checking: bool) -> list[np.ndarray]:
        found = []
        for name in ("living.zip", "cafe.zip"):
            x = sound.in_zip(self.materials / name, 1)
            cut = len(x) * 4 // 5
            found.append(x[cut:] if checking else x[:cut])
        return found

    def _spoken(self, salt: int, count: int, phrase, checking: bool = False) -> np.ndarray:
        """[count, steps, SIZE] of speech made now, by made-up people."""
        voices, features, noises = Voices(self.materials), Features(self.materials), self._noise(checking)
        words, rng = random.Random(self.seed * 1000 + salt), np.random.default_rng([self.seed, salt])
        out, told = [], time.monotonic()
        for i in range(count):
            spoken = voices.say(phrase(words), words, checking)
            out.append(features.of(sound.as_heard(_placed(spoken, rng), noises, rng)))
            if time.monotonic() - told > 20:
                told = time.monotonic()
                print(f"  {i + 1} of {count}", flush=True)
        return np.stack(out)

    def _listen(self, archive: str, checking: bool) -> np.ndarray:
        """Features of talk and noise, one run after another, with a row of NaN after each."""
        features, noises = Features(self.materials), self._noise(checking)
        rng = np.random.default_rng([self.seed, 3, checking])
        rows: list[np.ndarray] = []

        def add(audio: np.ndarray) -> None:
            rows.extend([features.of(audio), np.full((1, SIZE), np.nan, np.float32)])

        told, waiting, length = time.monotonic(), [], 0
        for n, clip in enumerate(sound.in_tar(self.materials / archive)):
            # Half as recorded and half as in a room; for checking everything as recorded.
            waiting.append(clip if checking or rng.random() < 0.5 else sound.as_heard(clip, noises, rng))
            length += len(clip)
            if length > 60 * sound.RATE:
                add(np.concatenate(waiting))
                waiting, length = [], 0
            if time.monotonic() - told > 20:
                told = time.monotonic()
                print(f"  {n + 1} recordings", flush=True)
        if waiting:
            add(np.concatenate(waiting))
        for noise in noises:
            add(noise)
        if not checking:
            for _ in range(10):
                add(sound.coloured_noise(20 * sound.RATE, rng) * float(rng.uniform(3, 3000)))
            add(np.zeros(5 * sound.RATE, np.float32))
        return np.concatenate(rows)

    # Result

    def _check(self, sounds: "Sounds", unheard: "Sounds") -> dict:
        """Trains FOLDS times, each without some of the recordings, and judges with those."""
        owner, going_on, noisy, talk, others, near, rooms = [], [], [], [], [], [], []
        for fold in range(FOLDS):
            print(f"Checking, {fold + 1} of {FOLDS}", flush=True)
            kept = [i % FOLDS == fold for i in range(max(len(self.said), len(self.other_said)))]
            said, tested = _split(self.said, kept)
            other_said, other_tested = _split(self.other_said, kept)
            trained = self._train(sounds, said, other_said, 100 + fold, tell=lambda _: None)
            rng = np.random.default_rng([self.seed, 6, fold])

            def scores(clips) -> list[np.ndarray]:
                return [trained.scores(windows(c)) for c in clips]
            owner += scores(self.features.of(_as_recorded(c.sound)) for c in tested if not c.goes_on)
            going_on += scores(self.features.of(_as_recorded(c.sound)) for c in tested if c.goes_on)
            noisy += scores(self._heard(tested, 5, rng, (5, 15)))
            talk += scores(self.features.of(_as_recorded(c.sound)) for c in other_tested)
            others += scores(unheard.others)
            near += scores(unheard.near)
            rooms += [trained.scores(windows(r)) for r in unheard.room if len(r) >= STEPS]
        found = check.thresholds(rooms + talk, others)
        hours = sum(len(r) for r in unheard.room) * STEP / sound.RATE / 3600
        report = {"recordings": len(self.said), "hours": round(hours, 2), "thresholds": found, "taken": {}, "false_wakes_per_hour": {}}
        for level, threshold in found.items():
            groups = {"owner": owner, "owner_going_on": going_on, "owner_noisy": noisy, "owner_other_words": talk, "others": others, "others_near": near}
            report["taken"][level] = {name: round(check.taken(clips, threshold), 3) for name, clips in groups.items() if clips}
            report["false_wakes_per_hour"][level] = round(sum(check.wakes(r, threshold) for r in rooms) / FOLDS / hours, 2)
        return report

    def _save(self, trained: head.Head, report: dict) -> None:
        self.out.parent.mkdir(parents=True, exist_ok=True)
        header = {
            "version": VERSION, "phrase": self.phrase, "reading": self.reading, "steps": STEPS, "size": SIZE,
            "hidden": head.HIDDEN, "in_a_row": check.IN_A_ROW, "thresholds": report["thresholds"], "report": report,
        }
        modelfile.write(self.out, header, trained.blocks())


@dataclass
class Said:
    """A recording of the owner."""
    sound: np.ndarray
    end: int        # the sample after the word
    goes_on: bool = False


@dataclass
class Sounds:
    """What must not wake it."""
    others: np.ndarray      # the word, said by others
    near: np.ndarray        # phrases near it
    room: list[np.ndarray]  # talk and noise


def _recordings(folder: Path) -> list[np.ndarray]:
    return [sound.read_wav(p) for p in sorted(folder.glob("*.wav"))]


def _placed(said: np.ndarray, rng: np.random.Generator, word_end: int | None = None) -> np.ndarray:
    """The word in a clip, ending just before the last AFTER steps, and what follows it."""
    if word_end is None:
        said = sound.trimmed(said)
        word_end = len(said)
    word, rest = said[:word_end], said[word_end:]
    clip = np.zeros(CLIP, np.float32)
    end = CLIP - AFTER * STEP - int(rng.integers(0, STEP))
    word = word[-end:]
    clip[end - len(word):end] = word
    rest = rest[: CLIP - end]
    clip[end:end + len(rest)] = rest
    return clip


def _as_recorded(x: np.ndarray) -> np.ndarray:
    """With a quiet room before and after, as the device hears it all day."""
    room = np.random.default_rng(1).standard_normal(sound.RATE // 5).astype(np.float32) * 0.003 * np.abs(x).max()
    room = np.resize(np.concatenate([room, room[::-1]]), int(2.5 * sound.RATE))
    return np.concatenate([room, x, room[: sound.RATE]])


def _split(clips: list, kept: list[bool]) -> tuple[list, list]:
    return [c for c, k in zip(clips, kept) if not k], [c for c, k in zip(clips, kept) if k]


def _flat(clips: np.ndarray) -> np.ndarray:
    return np.concatenate([windows(c) for c in clips])


def _runs(rows: np.ndarray) -> list[np.ndarray]:
    ends = np.flatnonzero(np.isnan(rows[:, 0]))
    return [r for a, b in zip([0, *(ends + 1)], ends) if len(r := rows[a:b])]
