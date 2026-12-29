# AGENTS.md

Trains a wake word for [MuseRooms](https://github.com/muserooms/android) from its owner's voice. Muse runs it on its VM, or on the owner's computer.

- This repository is public. Never commit a recording, a trained word (`.mrwake`) or anything else made from a person's voice.
- Code, comments and commit messages are in English. The documents are in English (`README.md`) and Japanese (`docs/ja/`); change
  both in the same commit. The Japanese is plain です・ます, with no space between Japanese and English words.
- The app must read and compute the same. `wakeword/modelfile.py` (the file) belongs to `voice/WakeModel.kt` there,
  `wakeword/mel.py` to `voice/MelBands.kt` (both are checked with `tests/mel.json`), and `wakeword/recordings.py` to `voice/WakeWish.kt`.
  A change that breaks either needs a new `VERSION` in both.
- The app names the tag that Muse checks out (`WakeWordCommands.kt`). Never move a tag.
- Everything fetched has a fixed address, a checksum and a license that allows commercial use (`wakeword/materials.py`).
- Only numpy and onnxruntime. The VM is small: keep the memory low, and every long step able to go on after a stop.
- What is kept between runs must not come from the owner's voice.
- Test with `python -m unittest discover -s tests` and `shellcheck -s sh train.sh`.
