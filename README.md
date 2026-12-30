# MuseRooms Wake Word

[![CI](https://img.shields.io/github/actions/workflow/status/muserooms/wakeword/test.yml?branch=main&label=CI)](https://github.com/muserooms/wakeword/actions/workflows/test.yml)
[![Coverage](https://img.shields.io/codecov/c/github/muserooms/wakeword?branch=main&label=coverage&logo=codecov&logoColor=white)](https://codecov.io/gh/muserooms/wakeword)

[日本語](docs/ja/README.md)

Trains a wake word of your own for [MuseRooms](https://github.com/muserooms/android), such as "Hey Jolly". It reacts to **your voice only**: other people saying the same word do not start a conversation.

It is in development. The part in MuseRooms that uses it is not released yet.

## How it is used

You do not run this yourself. You ask Muse for another wake word, and Muse does the rest:

1. Muse asks which word you want.
2. The Echo Show shows about 25 short lines, and you say them.
3. After you press "Send" on the screen, the recordings go to Muse.
4. Muse runs this program on its VM, or on your computer if it can use one and you agree.
5. Muse sends the result to the Echo Show. It comes into use when you press "Change" there.

## Run it by hand

Needed: Linux or macOS, Python 3.10 to 3.14 (onnxruntime is not made for 3.15 yet) and 3 GB of free disk. 1.5 GB of free memory is good to have. With less it says so and goes on; if the system ends it, run the same line again.

```sh
sh train.sh voice.zip wake.mrwake
```

`voice.zip` is what the Echo Show sends. The first run downloads about 1 GB of public files into `work/materials` and checks each against a fixed checksum. The script takes the first Python on the computer that the packages can be installed for; `PYTHON=python3.13 sh train.sh …` sets one. After a stop, run the same line again: it goes on where it was.

The last lines say `GOOD` or `NOT GOOD` with the reason. Do not use a word that is `NOT GOOD`.

With your own WAV files instead of the ZIP:

```sh
python -m wakeword train --phrase "Hey Jolly" --reading "ヘイ ジョリー" \
  --owner word/ --sentences sentences/ --talk talk/ --out wake.mrwake
```

The reading is how the word sounds in Japanese kana, for English words too. The program knows Japanese sounds only, and was tried with Japanese words; how well English ones work is not tested yet.

## How it works

- Sound becomes 96 numbers every 80 ms, with Google's speech embedding model. This is how [openWakeWord](https://github.com/dscripka/openWakeWord) works, too.
- A small network learns from the owner's recordings, heard in many ways: with echo, noise, and other loudness.
- Everything else is wrong for it: the same word from 2,000 made-up voices, phrases close to it, other words of the owner, talk, and the sounds of rooms.
- It trains five times without some of the recordings and is judged with those. The result decides how sure it must be on the Echo Show.

So far only made-up voices stood for "other people". It is not a lock: a recording of your voice, or a very similar one, may be taken.

## Your voice

- Nothing is sent anywhere. The program only downloads the files listed by `python -m wakeword materials`.
- The recordings it unpacks are deleted at the end. The ZIP is yours to delete.
- What is kept in `work/` for the next run does not come from your voice.
- `wake.mrwake` holds numbers learned from your voice, not sound. Do not publish it.

## License

[MIT](LICENSE). The files it downloads have their own: the speech embedding model Apache-2.0, LibriTTS-R, FLEURS and DEMAND CC BY 4.0, the Kokoro Speech Dataset CC0. openWakeWord's own models and data, which are for non-commercial use, are not used.
