from functools import partial

import pytest
import torch
from torch import Tensor
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe

from qwentorch.types.model_config import Qwen4ConfigType, Qwen4TextConfigType
from tests.oracle import CONFIGS_DIRECTORY, load_oracle_text_config


@pytest.fixture(autouse=True)
def fixed_seed() -> None:
    torch.manual_seed(0)


@pytest.fixture(autouse=True)
def deterministic_reference_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sparse attention's block scores tie often (many are exactly zero). The reference leaves ties to `topk` unless asked to be deterministic, as ours always is."""
    monkeypatch.setattr(modeling_qwen4_moe, "select_topk_indices", partial(modeling_qwen4_moe.select_topk_indices, deterministic=True))


@pytest.fixture(scope="session")
def config() -> Qwen4ConfigType:
    return Qwen4ConfigType.from_json((CONFIGS_DIRECTORY / "tiny.json").read_text())


@pytest.fixture(scope="session")
def text_config(config: Qwen4ConfigType) -> Qwen4TextConfigType:
    return config.text_config


@pytest.fixture
def token_ids(text_config: Qwen4TextConfigType) -> Tensor:
    """Two sequences of 150 tokens with end-of-sequence tokens inside, alone and back to back: n-grams must not reach across them."""
    token_ids = torch.randint(0, text_config.vocab_size, (2, 150))
    token_ids[:, [0, 40, 41, 99]] = text_config.eos_token_id
    return token_ids


@pytest.fixture(scope="session")
def oracle_text_config() -> Qwen4MoeTextConfig:
    return load_oracle_text_config("tiny")
