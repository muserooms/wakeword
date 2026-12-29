"""What needs numpy; the models are not needed."""
import io
import json
import struct
import unittest
from pathlib import Path

import numpy as np

from wakeword import check, course, features, head, mel, sound


class SoundTest(unittest.TestCase):
    def test_resampling_keeps_the_tone(self):
        t = np.arange(22_050) / 22_050
        out = sound.resample(np.sin(2 * np.pi * 440 * t).astype(np.float32), 22_050 / 16_000)
        self.assertEqual(len(out), 16_000)
        self.assertEqual(int(np.argmax(np.abs(np.fft.rfft(out)))), 440)

    def test_reads_float_wav(self):
        body = np.array([0.5, -0.25], "<f4").tobytes()
        fmt = struct.pack("<HHIIHH", 3, 1, 16_000, 64_000, 4, 32)
        data = b"RIFF" + struct.pack("<I", 0) + b"WAVEfmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", 8) + body
        np.testing.assert_allclose(sound.read_wav(io.BytesIO(data)), [0.5 * sound.FULL, -0.25 * sound.FULL])

    def test_as_heard_stays_in_range(self):
        rng = np.random.default_rng(1)
        clip = np.sin(np.arange(20_000) / 5).astype(np.float32) * 1000
        for _ in range(20):
            x = sound.as_heard(clip, [np.ones(5_000, np.float32)], rng)
            self.assertEqual(len(x), len(clip))
            self.assertTrue(np.isfinite(x).all() and np.abs(x).max() <= sound.FULL)


class MelTest(unittest.TestCase):
    def test_a_tone_is_in_its_band_and_loudness_shifts_all(self):
        t = np.arange(1_760) / 16_000
        x = np.sin(2 * np.pi * 1_000 * t)[None] * 1_000
        out = mel.frames(x)[0]
        self.assertEqual(out.shape, (8, mel.BANDS))
        edges = mel._to_hz(np.linspace(mel._to_mel(mel.LOW), mel._to_mel(mel.HIGH), mel.BANDS + 2))
        band = int(out.mean(0).argmax())
        self.assertTrue(edges[band] < 1_000 < edges[band + 2])
        np.testing.assert_allclose(mel.frames(x * 10)[0], out + 2, atol=1e-3)

    def test_the_app_is_checked_with_the_same_numbers(self):
        kept = json.loads((Path(__file__).parent / "mel.json").read_text())
        np.testing.assert_allclose(mel.frames(np.array([kept["samples"]], float))[0], kept["frames"], atol=2e-3)


class HeadTest(unittest.TestCase):
    def test_learns_and_comes_back_from_its_numbers(self):
        rng = np.random.default_rng(1)
        steps, size = 4, 8
        no = [rng.standard_normal((500, size)).astype(np.float32) for _ in range(4)]
        yes = rng.standard_normal((400, steps * size)).astype(np.float32)
        yes[:, :8] += 2.5
        near = rng.standard_normal((400, steps * size)).astype(np.float32)
        near[:, 8:16] += 2.5
        made = head.train(yes, [near], head.Negatives(no, steps), rng, steps=600, tell=lambda _: None)
        self.assertGreater(np.mean(made.scores(yes) > 0.5), 0.9)
        self.assertLess(np.mean(made.scores(near) > 0.5), 0.05)
        np.testing.assert_allclose(head.Head.from_blocks(made.blocks()).scores(yes), made.scores(yes), rtol=1e-5)

    def test_negatives_never_cross_two_runs(self):
        n = head.Negatives([np.zeros((3, 1), np.float32), np.ones((4, 1), np.float32)], 3)
        self.assertEqual([w.tolist() for w in n.at(np.arange(len(n)))], [[0, 0, 0], [1, 1, 1], [1, 1, 1]])


class CheckTest(unittest.TestCase):
    def test_wakes(self):
        scores = np.zeros(100)
        scores[10] = 1            # alone: not enough
        scores[20:24] = 1         # one wake
        scores[30:32] = 1         # too soon after it
        scores[60:62] = 1
        self.assertEqual(check.wakes(scores, 0.5), 2)

    def test_thresholds_leave_no_false_wake_and_keep_others_out(self):
        quiet, others = np.zeros(1000), [np.full(5, 0.2)] * 100
        self.assertEqual(check.thresholds([quiet], others), check.LEVELS)
        loud = quiet.copy()
        loud[100:102] = 0.9
        found = check.thresholds([loud], others)
        self.assertTrue(0.9 < found["high"] == found["default"] <= 0.92)
        self.assertGreater(check.thresholds([quiet], others + [np.full(5, 0.85)] * 5)["high"], 0.85)

    def test_runs_are_split_at_the_marks(self):
        rows = np.array([[1], [2], [np.nan], [3], [np.nan]], np.float32)
        self.assertEqual([r.ravel().tolist() for r in course._runs(rows)], [[1, 2], [3]])

    def test_a_clip_gives_a_window_for_the_word_and_each_step_after(self):
        steps = (course.CLIP - features.OVERLAP) // features.STEP - features.WARM
        self.assertEqual(len(features.windows(np.zeros((steps, features.SIZE)))), course.AFTER + 1)


if __name__ == "__main__":
    unittest.main()
