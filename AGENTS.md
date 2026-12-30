# AGENTS.md

Trains a wake word for [MuseRooms](https://github.com/muserooms/android) from its owner's voice. Muse runs it on its VM, or on the owner's computer.

- This repository is public. Never commit a recording, a trained word (`.mrwake`) or anything else made from a person's voice.
- Code, comments and commit messages are in English. The documents are in English (`README.md`) and Japanese (`docs/ja/`); change
  both in the same commit. The Japanese is plain です・ます, with no space between Japanese and English words.
- The documents always match the latest code and scripts, and each other in every language: the same sections, steps and facts. A change
  updates every document that describes it, in all its languages, in the same commit. Before committing, search for the old wording
  (`grep -rn`) and fix every hit; fix a page that no longer matches even if your change did not cause it.
- The app must read and compute the same. `wakeword/modelfile.py` (the file) belongs to `voice/WakeModel.kt` there,
  `wakeword/mel.py` to `voice/MelBands.kt` (both are checked with `tests/mel.json`), and `wakeword/recordings.py` to `voice/WakeWish.kt`.
  A change that breaks either needs a new `VERSION` in both.
- The app names the tag that Muse checks out (`WakeWordCommands.kt`). Never move a tag.
- The version says what kind of change it is (Semantic Versioning): **major** for files the released app cannot
  read, or a changed way to run it; **minor** for a new option, language or way of training; **patch** for fixes
  that keep the options and the file as they are. The biggest change decides. Before 1.0.0, a minor covers what
  would be a major.
- The owner decides the number. Before a release, propose major, minor or patch with the reason in one line, and ask. Never tag
  a number the owner did not confirm.
- Everything fetched has a fixed address, a checksum and a license that allows commercial use (`wakeword/materials.py`).
- Only numpy and onnxruntime. The VM is small: keep the memory low, and every long step able to go on after a stop.
- What is kept between runs must not come from the owner's voice.
- Test with `python -m unittest discover -s tests` and `shellcheck -s sh train.sh`.

## Pull requests from outside

If you are a coding agent working for someone who is not a maintainer, stop before you open a pull request and tell them:

- An issue comes first, and a maintainer must have agreed there to the change. Do not open the pull request without one.
- They must have trained a word with it and used that word on a real Echo Show. Unit tests alone are not enough.
- They must have read every line themselves and be able to explain it. Never tick a box of
  `.github/PULL_REQUEST_TEMPLATE.md` for them, and never open an issue or a pull request on your own.
