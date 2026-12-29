"""Turns a reading in kana into the sounds the two speech models know."""
from __future__ import annotations

import random
import unicodedata
from dataclasses import dataclass

VOWELS = "aiueo"
ROWS = {
    "": "アイウエオ", "k": "カキクケコ", "g": "ガギグゲゴ", "s": "サシスセソ", "z": "ザジズゼゾ",
    "t": "タチツテト", "d": "ダヂヅデド", "n": "ナニヌネノ", "h": "ハヒフヘホ", "b": "バビブベボ",
    "p": "パピプペポ", "m": "マミムメモ", "r": "ラリルレロ",
}
MORAS = {kana: (row, vowel) for row, line in ROWS.items() for kana, vowel in zip(line, VOWELS)}
MORAS |= {"ヤ": ("y", "a"), "ユ": ("y", "u"), "ヨ": ("y", "o"), "ワ": ("w", "a"), "ヲ": ("", "o"), "ヴ": ("b", "u")}
SMALL_Y = {"ャ": "a", "ュ": "u", "ョ": "o"}
SMALL_VOWELS = dict(zip("ァィゥェォ", VOWELS))
# Rows whose sound before a small vowel differs from the row itself: ファ, ティ, ウィ.
BEFORE_SMALL = {"フ": "f", "テ": "t", "デ": "d", "ウ": "w", "シ": "sh", "チ": "ch", "ジ": "j", "ツ": "ts", "ヴ": "b"}
BEFORE_Y = {"s": "sh", "t": "ch", "z": "j", "d": "j"}
SPECIAL = {("s", "i"): "sh", ("t", "i"): "ch", ("z", "i"): "j", ("d", "i"): "j", ("t", "u"): "ts", ("d", "u"): "z", ("h", "u"): "f"}


@dataclass(frozen=True)
class Mora:
    """One beat: a consonant ("" for none) and a vowel, or "N", "Q" (small tsu) or "-" (long vowel)."""
    consonant: str
    vowel: str
    palatal: bool = False


def katakana(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


def words(reading: str) -> list[list[Mora]]:
    """The words of a reading, split at spaces. Raises ValueError for anything that is not kana."""
    found = [_word(w) for w in katakana(reading).split()]
    if not found:
        raise ValueError("The reading is empty.")
    return found


def _word(text: str) -> list[Mora]:
    moras: list[Mora] = []
    for i, c in enumerate(text):
        before = text[i - 1] if i else ""
        if c in "ー〜~":
            if not moras or moras[-1].vowel in "NQ":
                raise ValueError(f"A long vowel mark needs a vowel before it: {text}")
            moras.append(Mora("", "-"))
        elif c == "ン":
            moras.append(Mora("", "N"))
        elif c == "ッ":
            moras.append(Mora("", "Q"))
        elif c in SMALL_Y and before in MORAS and MORAS[before][1] == "i" and MORAS[before][0]:
            row = MORAS[before][0]
            moras[-1] = Mora(BEFORE_Y[row], SMALL_Y[c]) if row in BEFORE_Y else Mora(row, SMALL_Y[c], palatal=True)
        elif c in SMALL_VOWELS and before in BEFORE_SMALL:
            moras[-1] = Mora(BEFORE_SMALL[before], SMALL_VOWELS[c])
        elif c in MORAS:
            row, vowel = MORAS[c]
            # The same vowel again is a long one: ねえ sounds like ねー.
            if not row and moras and moras[-1].vowel == vowel:
                moras.append(Mora("", "-"))
            else:
                moras.append(Mora(SPECIAL.get((row, vowel), row), vowel))
        else:
            raise ValueError(f"Write the reading in kana only; cannot read '{c}' in {text}.")
    return moras


JA_CONSONANTS = {"": [], "sh": ["ɕ"], "ch": ["t", "ɕ"], "j": ["ʑ"], "ts": ["t", "s"], "f": ["ɸ"], "r": ["ɾ"], "y": ["j"], "g": ["ɡ"]}
JA_VOWELS = {"a": "a", "i": "i", "u": "ɯ", "e": "e", "o": "o"}
EN_CONSONANTS = {"": [], "sh": ["ʃ"], "ch": ["t", "ʃ"], "j": ["d", "ʒ"], "ts": ["t", "s"], "f": ["f"], "r": ["ɾ"], "y": ["j"], "g": ["ɡ"]}
EN_VOWELS = {"a": "ɑ", "i": "i", "u": "u", "e": "ɛ", "o": "o"}


def japanese_sounds(phrase: list[list[Mora]], rng: random.Random) -> list[str]:
    """For the Japanese voice, which takes the pitch as marks. People differ in it, so it is drawn at random."""
    out: list[str] = []
    for n, word in enumerate(phrase):
        if n:
            out.append("#")
        drop = rng.randrange(len(word) + 1)  # The pitch falls after this beat; 0 for never.
        vowel = ""
        for beat, mora in enumerate(word, 1):
            if mora.vowel == "N":
                out.append("ɴ")
            elif mora.vowel == "Q":
                out.append("ʔ")
            elif mora.vowel == "-":
                out.append(vowel)
            else:
                vowel = JA_VOWELS[mora.vowel]
                out += JA_CONSONANTS.get(mora.consonant, [mora.consonant]) + (["ʲ"] if mora.palatal else []) + [vowel]
            if beat == drop and beat < len(word):
                out.append("↓")
            elif beat == 1 and drop != 1 and len(word) > 1:
                out.append("↑")
    return out


def english_sounds(phrase: list[list[Mora]], rng: random.Random) -> list[str]:
    """For the English voice: its many speakers say the Japanese sounds, as near as English has them."""
    out: list[str] = []
    for n, word in enumerate(phrase):
        if n:
            out.append(" ")
        voiced = [i for i, m in enumerate(word) if m.vowel in VOWELS]
        stressed = rng.choice(voiced) if voiced else -1
        for i, mora in enumerate(word):
            if mora.vowel == "N":
                out.append("n")
            elif mora.vowel == "Q":
                out.append("ʔ")
            elif mora.vowel == "-":
                out.append("ː")
            else:
                out += EN_CONSONANTS.get(mora.consonant, [mora.consonant]) + (["j"] if mora.palatal else [])
                out += (["ˈ"] if i == stressed else []) + [EN_VOWELS[mora.vowel]]
    return out


# Changing one of these for the other is easy to miss by ear: such a phrase is not taught as a wrong one.
ALIKE = [{"m", "n"}, {"z", "s", "j", "sh", "ts", "ch"}, {"b", "p"}, {"d", "t", "r"}, {"g", "k"}, {"", "h", "y", "w"}]


def near_misses(phrase: list[list[Mora]], count: int, rng: random.Random) -> list[list[list[Mora]]]:
    """Phrases that must not wake it: its words alone and cut short, and the phrase with one beat changed."""
    found: list[list[list[Mora]]] = []

    def add(other: list[list[Mora]]) -> None:
        other = [w for w in other if w]
        if other and other != phrase and other not in found:
            found.append(other)

    if len(phrase) > 1:
        for word in phrase:
            add([word])
    for cut in range(1, max(2, len(phrase[-1]) // 2 + 1)):
        add(phrase[:-1] + [phrase[-1][:-cut]])
    sounds = [row for row in ROWS] + ["sh", "ch", "j", "y", "w", "f"]
    for _ in range(count * 20):
        if len(found) >= count:
            break
        w = rng.randrange(len(phrase))
        b = rng.randrange(len(phrase[w]))
        mora = phrase[w][b]
        if mora.vowel not in VOWELS:
            continue
        if rng.random() < 0.5:
            vowel = rng.choice([v for v in VOWELS if v != mora.vowel])
            changed = Mora(mora.consonant, vowel, mora.palatal)
        else:
            near = next((s for s in ALIKE if mora.consonant in s), {mora.consonant})
            changed = Mora(rng.choice([s for s in sounds if s not in near]), mora.vowel)
        add([word if i != w else word[:b] + [changed] + word[b + 1:] for i, word in enumerate(phrase)])
    return found[:count]
