import json
import shutil
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import Qwen4MoeForConditionalGeneration, Qwen4MoeTextConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe

from qwentorch.data import datasets
from qwentorch.data.tokenizer import SampleEncoder, Tokenizer, load_tokenizer
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.model_config import Qwen4ConfigType, Qwen4TextConfigType
from qwentorch.types.training_config import TrainingConfigType
from tests.oracle import CONFIGS_DIRECTORY, load_oracle_config, load_oracle_text_config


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


@pytest.fixture(scope="session")
def micro_config_json() -> str:
    """`tiny.json` shrunk until a training step takes milliseconds on a CPU. The vocabulary stays, so real token ids fit."""
    raw = json.loads((CONFIGS_DIRECTORY / "tiny.json").read_text())
    raw["text_config"] |= {"hidden_size": 64, "num_hidden_layers": 4, "layer_types": ["linear_attention"] * 3 + ["full_attention"], "num_attention_heads": 2}
    raw["text_config"] |= {"indexer_budget": 16, "linear_num_key_heads": 2, "linear_num_value_heads": 2, "linear_key_head_dim": 16, "linear_value_head_dim": 16}
    raw["text_config"] |= {"num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "hc_lowrank": 8}
    raw["text_config"] |= {"ple_embed_dim": 64, "ngram_vocab_size_base": 2000}
    raw["vision_config"] |= {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "num_position_embeddings": 16, "out_hidden_size": 64}
    return json.dumps(raw)


@pytest.fixture(scope="session")
def micro_config(micro_config_json: str) -> Qwen4ConfigType:
    return Qwen4ConfigType.from_json(micro_config_json)


@pytest.fixture
def token_ids(text_config: Qwen4TextConfigType) -> Tensor:
    """Two sequences of 150 tokens with end-of-sequence tokens inside, alone and back to back: n-grams must not reach across them."""
    token_ids = torch.randint(0, text_config.vocab_size, (2, 150))
    token_ids[:, [0, 40, 41, 99]] = text_config.eos_token_id
    return token_ids


@pytest.fixture(params=[[70] + [1] * 80, [62, 3, 5, 80]], ids=["prompt-then-single-tokens", "uneven-pieces"])
def cuts(request: pytest.FixtureRequest) -> list[int]:
    """Two ways to feed 150 tokens in pieces: a prompt and then a token at a time, as generation does, and pieces that end inside blocks and n-grams."""
    return request.param


@pytest.fixture
def images() -> list[Tensor]:
    """Three images of different shapes: 2 x 3, 1 x 2 and 3 x 1 image tokens."""
    return [torch.randn(3, height, width) for height, width in ((64, 96), (32, 64), (96, 32))]


@pytest.fixture
def token_ids_with_images(config: Qwen4ConfigType, token_ids: Tensor) -> Tensor:
    """`token_ids` with room for `images`: two inside the first sequence, the third opening the second."""
    token_ids = token_ids.clone()
    token_ids[0, 10:16] = token_ids[0, 60:62] = token_ids[1, 0:3] = config.image_token_id
    return token_ids


@pytest.fixture(scope="session")
def oracle_text_config() -> Qwen4MoeTextConfig:
    return load_oracle_text_config("tiny")


@pytest.fixture(scope="session")
def tokenizer() -> Tokenizer:
    """The real tokenizer. Its two official files are downloaded into `datasets/tokenizer` on first use."""
    return load_tokenizer(CONFIGS_DIRECTORY.parent / "datasets/tokenizer")


@pytest.fixture(scope="session")
def encoder(tokenizer: Tokenizer, config: Qwen4ConfigType) -> SampleEncoder:
    """Keeps images between 1 and 16 image tokens."""
    return SampleEncoder(tokenizer, config.vision_config, min_image_pixels=32 * 32, max_image_pixels=128 * 128)


@pytest.fixture(scope="session")
def reference_model() -> Qwen4MoeForConditionalGeneration:
    torch.manual_seed(0)
    return Qwen4MoeForConditionalGeneration(load_oracle_config("tiny")).eval()


@pytest.fixture(scope="session")
def ported_model(config: Qwen4ConfigType, reference_model: Qwen4MoeForConditionalGeneration) -> ConditionalGenerationModel:
    """Our model carrying the reference model's weights, which also proves their names and shapes match.

    The reference has no multi-token prediction head: ours keeps the weights it was built with.
    """
    model = ConditionalGenerationModel(config).eval()
    missing, unexpected = model.load_state_dict(reference_model.state_dict(), strict=False)
    assert not unexpected and all(name.startswith("mtp.") for name in missing)
    return model


@pytest.fixture
def run_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tokenizer: Tokenizer, micro_config_json: str) -> Iterator[TrainingConfigType]:
    """A four-step run of the micro model in an empty working directory: the tokenizer is linked in and the stories' download is faked."""

    def fake_download(url: str, destination: Path, byte_limit: int) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text("".join(f"Story {number}: once there was a tiny model. It read and read.\n<|endoftext|>\n" for number in range(60)) + "Once up")
        return destination

    (tmp_path / "datasets").mkdir()
    (tmp_path / "datasets/tokenizer").symlink_to(CONFIGS_DIRECTORY.parent / "datasets/tokenizer")
    (tmp_path / "micro.json").write_text(micro_config_json)
    monkeypatch.setattr(datasets, "download", fake_download)
    monkeypatch.chdir(tmp_path)
    counts: dict[str, Any] = {
        "step_count": 4,
        "batch_size": 2,
        "sequence_length": 32,
        "caption_batch_every": 2,
        "caption_batch_size": 4,
        "warmup_step_count": 1,
        "dense_attention_step_count": 2,
    }
    counts |= {"validate_every": 2, "validation_batch_count": 1, "snapshot_every": 2, "tiny_stories_megabytes": 1, "shapes_image_count": 8}
    yield TrainingConfigType(slug="test-run", model_config_path=tmp_path / "micro.json", **counts)
    # Snapshots are large: they do not outlive the test.
    shutil.rmtree(tmp_path / "models", ignore_errors=True)
