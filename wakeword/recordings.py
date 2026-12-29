"""The ZIP the Echo Show sends: about.json (phrase, reading) and the owner's recordings in word/, sentences/ and talk/."""
from __future__ import annotations

import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

KINDS = ("word", "sentences", "talk")
MOST_FILES, MOST_BYTES = 200, 50_000_000


@dataclass
class Recordings:
    phrase: str
    reading: str
    folder: Path

    def of(self, kind: str) -> Path | None:
        folder = self.folder / kind
        return folder if folder.is_dir() else None


def unpack(source: Path, folder: Path) -> Recordings:
    """Takes only the files that belong there, whatever else is inside."""
    try:
        with zipfile.ZipFile(source) as z:
            about = json.loads(z.read("about.json").decode())
            found = [i for i in z.infolist() if re.fullmatch(rf"({'|'.join(KINDS)})/\d{{1,3}}\.wav", i.filename)]
            if not found or len(found) > MOST_FILES or sum(i.file_size for i in found) > MOST_BYTES:
                raise ValueError(f"{source} does not hold the recordings of one owner.")
            for kind in KINDS:
                for old in (folder / kind).glob("*.wav"):
                    old.unlink()
            for i in found:
                (folder / i.filename).parent.mkdir(parents=True, exist_ok=True)
                (folder / i.filename).write_bytes(z.read(i))
            return Recordings(str(about["phrase"]), str(about["reading"]), folder)
    except (OSError, zipfile.BadZipFile, KeyError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ValueError(f"{source} is not a ZIP from the Echo Show: {e}")
