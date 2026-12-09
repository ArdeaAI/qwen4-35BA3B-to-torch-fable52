from typing import Any

import pytest

from qwentorch.types.training_config import TrainingConfigType


@pytest.mark.parametrize(
    "fields",
    [
        {"stage": "finetune"},
        {"starting_run": "20261209_120000-pretrain"},
        {"step_count": 0},
        {"warmup_step_count": 0},
        {"min_image_pixels": 4096, "max_image_pixels": 1024},
        {"learning_rate": 0.0},
        {"weight_decay": -0.1},
        {"dense_attention_step_count": -1},
        {"draft_step_count": -1},
        {"draft_loss_weight": -0.1},
    ],
)
def test_invalid_training_config_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TrainingConfigType(**fields)


def test_post_training_defaults_move_trained_weights_less() -> None:
    pretraining, post_training = TrainingConfigType.for_stage("pretrain"), TrainingConfigType.for_stage("posttrain")

    assert pretraining == TrainingConfigType()
    assert (post_training.stage, post_training.slug, post_training.dense_attention_step_count) == ("posttrain", "posttrain", 0)
    assert post_training.learning_rate < pretraining.learning_rate and post_training.step_count < pretraining.step_count
    assert TrainingConfigType(stage="posttrain", starting_run="20261209_120000-pretrain").starting_run == "20261209_120000-pretrain"
