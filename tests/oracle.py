"""The transformers reference implementation, built from the same config files as ours. Tests only: `qwentorch` never imports transformers."""

import json
from pathlib import Path

from transformers import Qwen4MoeConfig, Qwen4MoeTextConfig

CONFIGS_DIRECTORY = Path(__file__).parent.parent / "configs"


def load_oracle_config(config_name: str) -> Qwen4MoeConfig:
    return Qwen4MoeConfig(**json.loads((CONFIGS_DIRECTORY / f"{config_name}.json").read_text()))


def load_oracle_text_config(config_name: str) -> Qwen4MoeTextConfig:
    text_config = load_oracle_config(config_name).text_config
    assert isinstance(text_config, Qwen4MoeTextConfig)
    return text_config
