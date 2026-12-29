"""The file MuseRooms reads: a magic line, a JSON header, then the numbers as little-endian float32.

It holds numbers only, never code or a graph to run, because it reaches the device from outside.
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

MAGIC = b"MRWAKE1\n"
MAX_HEADER = 16_384


def write(path: Path, header: dict, blocks: dict[str, bytes]) -> None:
    header = header | {"blocks": [[name, len(data) // 4] for name, data in blocks.items()]}
    text = json.dumps(header, ensure_ascii=False, sort_keys=True).encode()
    if len(text) > MAX_HEADER or any(len(data) % 4 for data in blocks.values()):
        raise ValueError("The model does not fit the file format.")
    part = path.with_name(path.name + ".part")
    part.write_bytes(MAGIC + struct.pack("<I", len(text)) + text + b"".join(blocks.values()))
    part.replace(path)


def read(path: Path) -> tuple[dict, dict[str, bytes]]:
    data = path.read_bytes()
    if not data.startswith(MAGIC) or len(data) < len(MAGIC) + 4:
        raise ValueError("Not a MuseRooms wake word.")
    (size,) = struct.unpack_from("<I", data, len(MAGIC))
    at = len(MAGIC) + 4 + size
    if size > MAX_HEADER or at > len(data):
        raise ValueError("The header is damaged.")
    header = json.loads(data[len(MAGIC) + 4:at])
    blocks = {}
    for name, count in header["blocks"]:
        blocks[name] = data[at:at + count * 4]
        at += count * 4
    if at != len(data):
        raise ValueError("The file has the wrong length.")
    return header, blocks
