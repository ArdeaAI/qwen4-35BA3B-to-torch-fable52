# /// script
# requires-python = ">=3.12"
# dependencies = ["rich"]
# ///
"""Fetches the official config and every tensor's name and shape from the Qwen4-35B-A3B checkpoint. No weights are downloaded."""

import json
import struct
from pathlib import Path
from urllib.request import Request, urlopen

from rich import print
from rich.progress import track

REPOSITORY_URL = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main"
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "configs/qwen4-35b-a3b.json"
TENSOR_SHAPES_PATH = PROJECT_ROOT / "tests/fixtures/qwen4-35b-a3b-tensor-shapes.json"


def fetch(file_name: str, byte_range: tuple[int, int] | None = None) -> bytes:
    headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
    with urlopen(Request(f"{REPOSITORY_URL}/{file_name}", headers=headers)) as response:
        return response.read()


def fetch_tensor_shapes(shard_name: str) -> dict[str, list[int]]:
    # A safetensors file opens with a little-endian u64 header length, then that many bytes of JSON describing every tensor.
    (header_length,) = struct.unpack("<Q", fetch(shard_name, (0, 7)))
    header = json.loads(fetch(shard_name, (8, 7 + header_length)))
    return {name: entry["shape"] for name, entry in header.items() if name != "__metadata__"}


def main() -> None:
    CONFIG_PATH.parent.mkdir(exist_ok=True)
    CONFIG_PATH.write_bytes(fetch("config.json"))

    shard_of_tensor: dict[str, str] = json.loads(fetch("model.safetensors.index.json"))["weight_map"]
    shapes: dict[str, list[int]] = {}
    for shard_name in track(sorted(set(shard_of_tensor.values())), description="Reading shard headers"):
        shapes |= fetch_tensor_shapes(shard_name)
    if shapes.keys() != shard_of_tensor.keys():
        raise SystemExit(f"Shard headers and the index disagree on {len(shapes.keys() ^ shard_of_tensor.keys())} tensor names.")

    lines = ",\n".join(f"  {json.dumps(name)}: {json.dumps(shape)}" for name, shape in sorted(shapes.items()))
    TENSOR_SHAPES_PATH.parent.mkdir(exist_ok=True)
    TENSOR_SHAPES_PATH.write_text(f"{{\n{lines}\n}}\n")
    print(f"Wrote {CONFIG_PATH.relative_to(PROJECT_ROOT)} and {len(shapes)} tensor shapes to {TENSOR_SHAPES_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
