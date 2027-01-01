"""Packs voices for Qwen, each the JSON the engine makes of a recording (`<voice>.<language>.json`), into one file that the
server carries (`crates/server/assets/voices/premade.bin`, read by `premade.rs`): a tenth of their size.

    python3 pack-voices.py <folder of the JSON files> <out>
"""

import json
import struct
import sys
from pathlib import Path

LANGUAGES = ["de", "en", "es", "fr", "it", "pt", "ru", "ja", "ko"]
folder, out = Path(sys.argv[1]), Path(sys.argv[2])


def order(path):
    voice, language = path.stem.split(".")
    return LANGUAGES.index(language), voice


packed = b""
for path in sorted(folder.glob("*.json"), key=order):
    voice, language = path.stem.split(".")
    made = json.loads(path.read_text())
    text = made["text"].encode()
    assert len(voice) == len(language) == 2 and len(made["speaker"]) == 2048 and all(len(row) == 16 for row in made["codes"])
    packed += voice.encode() + language.encode() + struct.pack("<HH", len(text), len(made["codes"])) + text
    packed += struct.pack("<2048f", *made["speaker"])
    packed += b"".join(struct.pack("<16H", *row) for row in made["codes"])
out.write_bytes(packed)
print(len(packed), "bytes")
