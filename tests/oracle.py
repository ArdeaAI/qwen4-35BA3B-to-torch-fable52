"""The transformers reference implementation, built from the same config files as ours. Tests only: `qwentorch` never imports transformers."""

import json
import re
from pathlib import Path

from torch import nn
from transformers import Qwen4MoeConfig, Qwen4MoeTextConfig

CONFIGS_DIRECTORY = Path(__file__).parent.parent / "configs"
_SHARD_OF_TABLE = re.compile(r"\.shard_\d+\.weight$")


def load_oracle_config(config_name: str) -> Qwen4MoeConfig:
    return Qwen4MoeConfig(**json.loads((CONFIGS_DIRECTORY / f"{config_name}.json").read_text()))


def load_oracle_text_config(config_name: str) -> Qwen4MoeTextConfig:
    text_config = load_oracle_config(config_name).text_config
    assert isinstance(text_config, Qwen4MoeTextConfig)
    return text_config


def load_checkpoint_tensor_shapes() -> dict[str, list[int]]:
    """Tensor names and shapes of the official checkpoint.

    The checkpoint saves each n-gram table as row shards; they are merged here into the single table a model holds in memory.
    """
    shapes: dict[str, list[int]] = {}
    for name, shape in json.loads((Path(__file__).parent / "fixtures/qwen4-35b-a3b-tensor-shapes.json").read_text()).items():
        if _SHARD_OF_TABLE.search(name):
            table = _SHARD_OF_TABLE.sub(".weight", name)
            shapes[table] = [shapes.get(table, [0])[0] + shape[0], shape[1]]
        else:
            shapes[name] = shape
    return shapes


def share_random_weights(theirs: nn.Module, ours: nn.Module) -> None:
    """Randomizes the reference module's weights, then loads them into ours.

    A reference module built on its own starts from zeros or uninitialized memory, hence the randomizing.
    The load is strict, so it also proves our parameter names and shapes match the reference.
    """
    for parameter in theirs.parameters():
        nn.init.uniform_(parameter, -0.5, 0.5)
    ours.load_state_dict(theirs.state_dict())
