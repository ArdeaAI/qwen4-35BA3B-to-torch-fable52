from typing import Any

import pytest

from qwentorch.types.training_config import TrainingConfigType


@pytest.mark.parametrize(
    "fields",
    [
        {"step_count": 0},
        {"warmup_step_count": 0},
        {"min_image_pixels": 4096, "max_image_pixels": 1024},
        {"learning_rate": 0.0},
        {"weight_decay": -0.1},
        {"dense_attention_step_count": -1},
    ],
)
def test_invalid_training_config_is_rejected(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        TrainingConfigType(**fields)
