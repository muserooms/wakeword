import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from wakeword import check
from wakeword.recordings import unpack


class RecordingsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def zip(self, **more):
        path = self.root / "voice.zip"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("about.json", json.dumps({"phrase": "ねえミューズ", "reading": "ねえ ミューズ"}))
            for name, data in more.items():
                z.writestr(name.replace("__", "/"), data)
        return path

    def test_takes_the_recordings_and_nothing_else(self):
        path = self.zip(**{"word__01.wav": b"a", "talk__01.wav": b"b", "../out.wav": b"c", "word__../../out.wav": b"d", "word__run.sh": b"e"})
        r = unpack(path, self.root / "in")
        self.assertEqual((r.phrase, r.reading), ("ねえミューズ", "ねえ ミューズ"))
        self.assertEqual(sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()), ["in/talk/01.wav", "in/word/01.wav", "voice.zip"])
        self.assertIsNone(r.of("sentences"))

    def test_an_earlier_voice_does_not_stay(self):
        unpack(self.zip(**{"word__01.wav": b"a", "word__02.wav": b"a"}), self.root / "in")
        unpack(self.zip(**{"word__01.wav": b"b"}), self.root / "in")
        self.assertEqual([p.name for p in (self.root / "in/word").iterdir()], ["01.wav"])

    def test_another_file_is_refused(self):
        other = self.root / "x"
        other.write_bytes(b"no")
        for path in (other, self.root / "missing", self.zip()):
            with self.assertRaises(ValueError):
                unpack(path, self.root / "in")

    def test_says_what_is_wrong_with_a_model(self):
        good = {"taken": {"default": {"owner": 1.0, "owner_going_on": 0.9, "others": 0.0, "others_near": 0.0}}, "false_wakes_per_hour": {"default": 0.0}}
        self.assertEqual(check.problems(good), [])
        good["taken"]["default"]["owner_going_on"] = 0.4
        good["false_wakes_per_hour"]["default"] = 3
        self.assertEqual(len(check.problems(good)), 2)


if __name__ == "__main__":
    unittest.main()
