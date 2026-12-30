# Changelog

## [Unreleased]

## [0.1.2] - 2026-12-30

- `train.sh` goes on with less than 1.5 GB of free memory, and says so. It refused to start before, though a VM often gives more than it shows as free.

## [0.1.1] - 2026-12-29

- `train.sh` tries the Pythons on the computer until the packages can be installed for one. It took `python3` before, and stopped where
  that is 3.15, which onnxruntime is not made for yet.
- A setup that failed is no longer left behind; the next run stopped at it again.

## [0.1.0] - 2026-12-29

- The first version, taken from muserooms/android: trains a wake word that reacts to its owner's voice only, from the ZIP an Echo Show with
  MuseRooms sends or from folders of WAV files.
- `train.sh` checks the machine, installs what is needed, also where Python has no venv, and trains.
