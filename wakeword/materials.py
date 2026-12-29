"""The public files the training needs: where from, how big, under which licence, and how each is checked."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

VOICES = "https://huggingface.co/rhasspy/piper-voices/resolve/b35e8d70c72a6e090b48d2886a80bce91d8a9593"
FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/70bb2e84b976b7e960aa89f1c648e09c59f894dd/data/ja_jp/audio"
OPEN_WAKE_WORD = "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1"
DEMAND = "https://zenodo.org/api/records/1227121/files"


@dataclass(frozen=True)
class Material:
    name: str
    url: str
    size: int  # bytes, roughly
    licence: str
    checksum: str  # "sha256:…" or "md5:…"


ALL = [
    Material("embedding.onnx", f"{OPEN_WAKE_WORD}/embedding_model.onnx", 1_326_578, "Apache-2.0 (Google speech_embedding)",
             "sha256:70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f"),
    Material("many.onnx", f"{VOICES}/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx", 78_600_000, "CC BY 4.0 (LibriTTS-R)",
             "sha256:10bb85e071d616fcf4071f369f1799d0491492ab3c5d552ec19fb548fac13195"),
    Material("many.json", f"{VOICES}/en/en_US/libritts_r/medium/en_US-libritts_r-medium.onnx.json", 20_000, "CC BY 4.0 (LibriTTS-R)",
             "sha256:b471dc60d2d8335e819c393d196d6fbf792817f40051257b269878505bc9afb3"),
    Material("japanese.onnx", f"{VOICES}/ja/ja_JP/kokoro/medium/ja_JP-kokoro-medium.onnx", 63_200_000, "CC0 (Kokoro Speech Dataset)",
             "sha256:7212b8a3da662970fe3780f76b9c7a3e385a329914140a5c7102eee6a1c35742"),
    Material("japanese.json", f"{VOICES}/ja/ja_JP/kokoro/medium/ja_JP-kokoro-medium.onnx.json", 5_000, "CC0 (Kokoro Speech Dataset)",
             "sha256:c4ba02362ef8b2dd13ce5b61faefa8c944a9a7fa9eef0d0f0302b242ee836e11"),
    Material("talk-train.tar.gz", f"{FLEURS}/test.tar.gz", 448_800_000, "CC BY 4.0 (FLEURS)",
             "sha256:5de465fa7aaafc4e2c13aba44771550b8cd2dd29bb9b265daeb6d92ca8e0c136"),
    Material("talk-check.tar.gz", f"{FLEURS}/dev.tar.gz", 179_400_000, "CC BY 4.0 (FLEURS)",
             "sha256:2547f19203e1272aeba99c2235326fea525d6cfb9348bafbea2c3a7929e8e441"),
    Material("living.zip", f"{DEMAND}/DLIVING_16k.zip/content", 80_170_627, "CC BY 4.0 (DEMAND)", "md5:46741384d9e434a0bd8b3ec1830b6052"),
    Material("cafe.zip", f"{DEMAND}/PCAFETER_16k.zip/content", 107_431_494, "CC BY 4.0 (DEMAND)", "md5:99927d148128254141a9417d051510bb"),
]


def missing(folder: Path) -> list[Material]:
    return [m for m in ALL if not (folder / m.name).exists()]


def fetch(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    wanted = missing(folder)
    need = sum(m.size for m in wanted)
    if shutil.disk_usage(folder).free < need * 2:
        raise SystemExit(f"Not enough free space: {need * 2 / 1e6:.0f} MB are needed in {folder}.")
    for material in wanted:
        print(f"Fetching {material.name} ({material.size / 1e6:.0f} MB, {material.licence})", flush=True)
        part = folder / (material.name + ".part")
        kind, _, expected = material.checksum.partition(":")
        digest = hashlib.new(kind)
        request = urllib.request.Request(material.url, headers={"User-Agent": "wakeword-trainer"})
        with urllib.request.urlopen(request, timeout=60) as source, part.open("wb") as out:
            while block := source.read(1 << 20):
                digest.update(block)
                out.write(block)
        if digest.hexdigest() != expected:
            part.unlink()
            raise SystemExit(f"{material.name} is not the expected file. Nothing was kept.")
        part.rename(folder / material.name)
