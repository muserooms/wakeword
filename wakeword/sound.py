"""Sound at 16 kHz as float32 in the range of 16-bit samples: reading, resampling, rooms and noise."""
from __future__ import annotations

import io
import tarfile
import wave
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np

RATE = 16_000
FULL = 32_767.0


def read_wav(source) -> np.ndarray:
    """A WAV file of 16-bit or 32-bit float samples; the first channel, at 16 kHz."""
    data = source.read() if hasattr(source, "read") else Path(source).read_bytes()
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() != 2:
                raise ValueError("Only 16-bit WAV files can be read.")
            samples = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels())[:, 0].astype(np.float32)
            rate = w.getframerate()
    except wave.Error:
        samples, rate = _float_wav(data)
    return resample(samples, rate / RATE)


def _float_wav(data: bytes) -> tuple[np.ndarray, int]:
    """The wave module of Python reads no float samples; FLEURS has them."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Not a WAV file.")
    at, channels, rate, bits, kind = 12, 1, RATE, 0, 0
    while at + 8 <= len(data):
        name, size = data[at:at + 4], int.from_bytes(data[at + 4:at + 8], "little")
        body = data[at + 8:at + 8 + size]
        if name == b"fmt ":
            kind, channels, rate, bits = (int.from_bytes(body[a:b], "little") for a, b in ((0, 2), (2, 4), (4, 8), (14, 16)))
        elif name == b"data":
            if bits != 32 or kind not in (3, 0xFFFE):
                raise ValueError("Only 16-bit and 32-bit float WAV files can be read.")
            body = body[:len(body) // (4 * channels) * 4 * channels]
            return np.frombuffer(body, "<f4").reshape(-1, channels)[:, 0] * FULL, rate
        at += 8 + size + size % 2
    raise ValueError("The WAV file has no sound.")


def in_tar(path: Path) -> Iterator[np.ndarray]:
    """Every WAV of an archive, read in place: unpacking would take the space twice."""
    with tarfile.open(path, "r|gz") as tar:
        for member in tar:
            if member.isfile() and member.name.endswith(".wav"):
                yield read_wav(tar.extractfile(member))


def in_zip(path: Path, limit: int) -> np.ndarray:
    """The first [limit] WAVs of an archive, one after another."""
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".wav"))[:limit]
        return np.concatenate([read_wav(z.open(n)) for n in names])


def resample(x: np.ndarray, step: float) -> np.ndarray:
    """Takes one sample every [step]: above 1 it gets shorter (and higher, when the rate stays the same)."""
    if abs(step - 1) < 1e-6 or not len(x):
        return x.astype(np.float32)
    # The FFT of a length with large prime factors is slow, so silence is added up to an easy one.
    size = -(-len(x) // 1024) * 1024
    spectrum = np.fft.rfft(x, size)
    out = max(2, round(size / step))
    bins = out // 2 + 1
    spectrum = spectrum[:bins] if len(spectrum) >= bins else np.pad(spectrum, (0, bins - len(spectrum)))
    y = np.fft.irfft(spectrum, out) * (out / size)
    return y[:max(1, round(len(x) / step))].astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)) + 1e-9))


def trimmed(x: np.ndarray) -> np.ndarray:
    """Without the silence at both ends."""
    if not len(x):
        return x
    loud = np.flatnonzero(np.abs(x) > 0.03 * np.abs(x).max())
    return x[loud[0]:loud[-1] + 1] if len(loud) else x


def spoken(x: np.ndarray) -> np.ndarray:
    """A recording made in a room, without what comes before and after the voice: clearly louder than the room's own sound."""
    size = RATE // 100
    n = len(x) // size
    if n < 10:
        return x
    loud = np.sqrt(np.mean(np.square(x[: n * size].reshape(n, size)), 1))
    loud = np.convolve(loud, np.ones(3) / 3, "same")
    over = np.flatnonzero(loud > max(0.08 * loud.max(), min(3 * np.sort(loud)[: n // 10 + 1].mean(), 0.3 * loud.max())))
    return x[over[0] * size:(over[-1] + 1) * size]


def in_a_room(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """With the echo of a made-up room: noise that dies away after the direct sound."""
    seconds = rng.uniform(0.1, 0.5)
    n = int(RATE * seconds)
    tail = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    tail[: int(RATE * rng.uniform(0.002, 0.01))] = 0
    tail *= rng.uniform(0.1, 0.7) / (np.sqrt(np.sum(tail**2)) + 1e-9)
    tail[0] = 1
    size = 1 << int(np.ceil(np.log2(len(x) + n)))
    return np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(tail, size), size)[: len(x)].astype(np.float32)


def coloured_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """Like a fan or traffic: more low sound than high."""
    spectrum = np.fft.rfft(rng.standard_normal(n))
    spectrum *= np.maximum(np.arange(len(spectrum)), 20.0) ** -rng.uniform(0, 1)
    x = np.fft.irfft(spectrum, n)
    return (x / rms(x)).astype(np.float32)


def as_heard(clip: np.ndarray, noises: list[np.ndarray], rng: np.random.Generator, snr: tuple[float, float] = (0, 25)) -> np.ndarray:
    """The clip as the Echo Show would hear it: some echo, some noise, and any loudness."""
    x = in_a_room(clip, rng) if rng.random() < 0.7 else clip
    voice = rms(trimmed(x)) if np.abs(x).max() > 0 else 1.0
    if noises and rng.random() < 0.7:
        source = noises[rng.integers(len(noises))]
        at = rng.integers(max(1, len(source) - len(x)))
        noise = np.resize(source[at:at + len(x)], len(x))
        noise = noise / rms(noise)
    else:
        noise = coloured_noise(len(x), rng)
    x = x / voice + noise * 10 ** (-rng.uniform(*snr) / 20)
    peak = FULL * 10 ** (-rng.uniform(1, 30) / 20)
    return (x * peak / (np.abs(x).max() + 1e-9)).astype(np.float32)
