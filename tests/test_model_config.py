import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from qwentorch.types.model_config import MultiTokenPredictionConfigType, Qwen4ConfigType

PROJECT_ROOT = Path(__file__).parent.parent


def load_config(config_name: str) -> Qwen4ConfigType:
    return Qwen4ConfigType.from_json((PROJECT_ROOT / "configs" / f"{config_name}.json").read_text())


@pytest.mark.parametrize(("config_name", "hidden_size", "layer_count"), [("qwen4-35b-a3b", 2048, 40), ("tiny", 256, 8)])
def test_config_file_loads(config_name: str, hidden_size: int, layer_count: int) -> None:
    text_config = load_config(config_name).text_config
    assert (text_config.hidden_size, len(text_config.layer_types)) == (hidden_size, layer_count)


def test_unmodeled_key_is_rejected() -> None:
    raw = json.loads((PROJECT_ROOT / "configs/tiny.json").read_text())
    raw["text_config"]["unmodeled_setting"] = 1
    with pytest.raises(ValueError, match="unmodeled_setting"):
        Qwen4ConfigType.from_json(json.dumps(raw))


@pytest.mark.parametrize(
    "broken_fields",
    [
        {"layer_types": ("linear_attention",)},
        {"num_key_value_heads": 3},
        {"indexer_budget": 63},
        {"indexer_head_dim": 8},
        {"output_gate_type": "tanh"},
        {"num_experts_per_tok": 33},
        {"hc_count": 1},
        {"ple_embed_dim": 250},
        {"ple_layer_ids": (4,)},
        {"tie_word_embeddings": True},
        {"mtp_num_hidden_layers": 2},
        {"mtp_use_dedicated_embeddings": True},
        {"mtp": MultiTokenPredictionConfigType(num_hidden_layers=1, layer_types=("full_attention",), rope_theta=1e7, hybrid=True, mtp_use_hidden_state_from_layer=3)},
    ],
)
def test_invalid_architecture_is_rejected(broken_fields: dict[str, Any]) -> None:
    text_config = load_config("tiny").text_config
    with pytest.raises(ValueError):
        replace(text_config, **broken_fields)


def test_the_multi_token_prediction_layers_take_their_own_types_and_rotation_and_no_ngram_embedding() -> None:
    text_config = load_config("tiny").text_config
    text_config = replace(text_config, mtp=replace(text_config.mtp, rope_theta=5.0))

    head_config = text_config.for_multi_token_prediction()

    assert (head_config.num_hidden_layers, head_config.layer_types, head_config.ple_layer_ids, head_config.rope_parameters.rope_theta) == (1, ("full_attention",), (), 5.0)
    body_settings = {"num_hidden_layers": 8, "layer_types": text_config.layer_types, "ple_layer_ids": text_config.ple_layer_ids, "rope_parameters": text_config.rope_parameters}
    assert replace(head_config, **body_settings) == text_config


@pytest.mark.parametrize("broken_fields", [{"num_heads": 3}, {"num_heads": 64}, {"num_position_embeddings": 250}])
def test_invalid_vision_architecture_is_rejected(broken_fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        replace(load_config("tiny").vision_config, **broken_fields)


def test_official_config_agrees_with_checkpoint_tensors() -> None:
    text_config = load_config("qwen4-35b-a3b").text_config
    tensor_shapes: dict[str, list[int]] = json.loads((PROJECT_ROOT / "tests/fixtures/qwen4-35b-a3b-tensor-shapes.json").read_text())

    assert tensor_shapes["model.language_model.embed_tokens.weight"] == [text_config.vocab_size, text_config.hidden_size]
    for layer_index, layer_type in enumerate(text_config.layer_types):
        layer = f"model.language_model.layers.{layer_index}"
        assert (f"{layer}.linear_attn.out_proj.weight" in tensor_shapes) == (layer_type == "linear_attention")
        assert (f"{layer}.self_attn.o_proj.weight" in tensor_shapes) == (layer_type == "full_attention")
        assert (f"{layer}.ple.value_proj.weight" in tensor_shapes) == (layer_index + 1 in text_config.ple_layer_ids)
