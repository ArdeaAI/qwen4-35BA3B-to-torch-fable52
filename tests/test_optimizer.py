import pytest

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.training.optimizer import build_optimizer, learning_rate_at
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.training_config import TrainingConfigType


def test_learning_rate_warms_up_then_decays_to_a_tenth() -> None:
    config = TrainingConfigType(step_count=100, warmup_step_count=10, learning_rate=1.0)

    rates = [learning_rate_at(step, config) for step in range(1, 101)]

    assert rates[:10] == pytest.approx([step / 10 for step in range(1, 11)])
    assert rates[9:] == sorted(rates[9:], reverse=True)
    assert rates[-1] == pytest.approx(0.1)


def test_weight_decay_spares_embeddings_and_vectors(micro_config: Qwen4ConfigType) -> None:
    model = ConditionalGenerationModel(micro_config)
    names = {id(parameter): name for name, parameter in model.named_parameters()}

    decayed, spared = build_optimizer(model, TrainingConfigType(weight_decay=0.1)).param_groups
    decayed_names, spared_names = ({names[id(parameter)] for parameter in group["params"]} for group in (decayed, spared))

    assert (decayed["weight_decay"], spared["weight_decay"]) == (0.1, 0.0)
    assert decayed_names | spared_names == set(names.values()) and not decayed_names & spared_names
    assert {"model.language_model.embed_tokens.weight", "model.visual.pos_embed.weight", "model.language_model.layers.0.linear_attn.A_log"} <= spared_names
    assert any(name.endswith("ngram_embedding.weight") for name in spared_names)
    assert {"lm_head.weight", "model.language_model.layers.0.mlp.experts.down_proj", "model.language_model.layers.0.mlp.gate.weight"} <= decayed_names
