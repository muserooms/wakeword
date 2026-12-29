import random
import tempfile
import unittest
from pathlib import Path

from wakeword import kana, materials, modelfile
from wakeword.kana import Mora


class KanaTest(unittest.TestCase):
    def test_nee_muse(self):
        self.assertEqual(kana.words("ねえ ミューズ"), [
            [Mora("n", "e"), Mora("", "-")], [Mora("m", "u", True), Mora("", "-"), Mora("z", "u")]])
        self.assertEqual(kana.words("ねー　みゅーず"), kana.words("ねえ ミューズ"))

    def test_sounds_that_differ_from_their_row(self):
        self.assertEqual(kana.words("シチツフジ")[0], [Mora("sh", "i"), Mora("ch", "i"), Mora("ts", "u"), Mora("f", "u"), Mora("j", "i")])
        self.assertEqual(kana.words("チャファティ")[0], [Mora("ch", "a"), Mora("f", "a"), Mora("t", "i")])
        self.assertEqual(kana.words("ロボット")[0][2], Mora("", "Q"))

    def test_only_kana(self):
        for wrong in ("", "  ", "hey muse", "音楽", "ーあ", "ゃあ"):
            with self.assertRaises(ValueError, msg=wrong):
                kana.words(wrong)

    def test_every_kana_has_sounds_both_voices_know(self):
        known = set("abdefhijkmnopstuvwzɑɛɡɴɕɯɸɾʃʑʒʔʲˈː#↑↓ ")
        text = "".join(kana.MORAS) + "キャシュチョジャンッファティー"
        for seed in range(20):
            for sounds in (kana.japanese_sounds, kana.english_sounds):
                self.assertLessEqual(set(sounds(kana.words(text + " " + text), random.Random(seed))), known)

    def test_long_vowel_repeats_in_japanese(self):
        said = [s for s in kana.japanese_sounds(kana.words("ねえ ミューズ"), random.Random(1)) if s not in "↑↓"]
        self.assertEqual(said, ["n", "e", "e", "#", "m", "ʲ", "ɯ", "ɯ", "z", "ɯ"])

    def test_near_misses_are_other_phrases(self):
        phrase = kana.words("ねえ ミューズ")
        found = kana.near_misses(phrase, 40, random.Random(1))
        self.assertGreater(len(found), 25)
        self.assertNotIn(phrase, found)
        self.assertIn(kana.words("ミューズ"), found)
        # ニューズ is too near to teach as wrong.
        self.assertNotIn(kana.words("ねえ ニューズ"), found)
        self.assertEqual(len(found), len({str(f) for f in found}))


class FileTest(unittest.TestCase):
    def test_comes_back_and_damage_is_noticed(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.mrwake"
            modelfile.write(path, {"phrase": "ねえミューズ"}, {"a": b"\0" * 8, "b": b"\1" * 4})
            header, blocks = modelfile.read(path)
            self.assertEqual((header["phrase"], blocks), ("ねえミューズ", {"a": b"\0" * 8, "b": b"\1" * 4}))
            for damaged in (path.read_bytes()[:-1], path.read_bytes() + b"\0", b"other"):
                path.write_bytes(damaged)
                with self.assertRaises(ValueError):
                    modelfile.read(path)


class MaterialsTest(unittest.TestCase):
    def test_every_file_is_fixed_and_has_a_licence(self):
        self.assertEqual(len({m.name for m in materials.ALL}), len(materials.ALL))
        for m in materials.ALL:
            self.assertTrue(m.url.startswith("https://") and m.licence and "/main/" not in m.url, m.name)


if __name__ == "__main__":
    unittest.main()
