import unittest

import numpy as np

from wakeword import align, course, sound


def tones(seconds, rng):
    """Like speech in that it changes all the time: a new chord every 60 ms."""
    n = int(sound.RATE * 0.06)
    t = np.arange(n) / sound.RATE
    return np.concatenate([
        sum(np.sin(2 * np.pi * hz * t) for hz in rng.uniform(150, 3500, 3)) * 1000 for _ in range(round(seconds / 0.06))
    ]).astype(np.float32)


class AlignTest(unittest.TestCase):
    def test_finds_the_end_at_another_speed(self):
        rng = np.random.default_rng(1)
        word, rest = tones(0.9, rng), tones(1.2, rng)
        for speed in (0.8, 1.0, 1.25):
            said = sound.resample(word, speed)
            self.assertAlmostEqual(align.word_end(np.concatenate([said, rest]), [word]), len(said), delta=sound.RATE * 0.05)

    def test_the_room_is_cut_off(self):
        rng = np.random.default_rng(2)
        room = lambda s: rng.standard_normal(int(s * sound.RATE)).astype(np.float32) * 60
        word = tones(0.9, rng)
        self.assertAlmostEqual(len(sound.spoken(np.concatenate([room(0.4), word, room(0.5)]))), len(word), delta=sound.RATE * 0.05)

    def test_what_follows_the_word_is_kept_after_it(self):
        said = np.concatenate([np.full(8000, 1.0), np.full(30_000, 2.0)]).astype(np.float32)
        clip = course._placed(said, np.random.default_rng(3), 8000)
        self.assertEqual(len(clip), course.CLIP)
        self.assertEqual((clip == 1).sum(), 8000)
        after = (clip == 2).sum()
        self.assertTrue(course.AFTER * course.STEP <= after < (course.AFTER + 1) * course.STEP)
        self.assertEqual(clip[-1], 2)


if __name__ == "__main__":
    unittest.main()
