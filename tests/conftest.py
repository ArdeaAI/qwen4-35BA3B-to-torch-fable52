import pytest
import torch
from transformers import Qwen4MoeTextConfig

from qwentorch.types.model_config import Qwen4ConfigType, Qwen4TextConfigType
from tests.oracle import CONFIGS_DIRECTORY, load_oracle_text_config


@pytest.fixture(autouse=True)
def fixed_seed() -> None:
    torch.manual_seed(0)


@pytest.fixture(scope="session")
def text_config() -> Qwen4TextConfigType:
    return Qwen4ConfigType.from_json((CONFIGS_DIRECTORY / "tiny.json").read_text()).text_config


@pytest.fixture(scope="session")
def oracle_text_config() -> Qwen4MoeTextConfig:
    return load_oracle_text_config("tiny")
