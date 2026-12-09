from typing import Any

import pytest
import torch
from torch import Tensor
from torch.testing import assert_close

from qwentorch.inference.sampling import sample_next_token
from qwentorch.types.generation_config import GenerationConfigType

PROBABILITIES = torch.tensor([0.05, 0.5, 0.15, 0.3])
# One draw per row.
LOGITS = PROBABILITIES.log().expand(20_000, -1)


def test_zero_temperature_takes_the_likeliest() -> None:
    assert sample_next_token(LOGITS, GenerationConfigType(temperature=0)).unique().tolist() == [1]


@pytest.mark.parametrize(
    ("settings", "expected_odds"),
    [
        ({"top_p": 1.0}, PROBABILITIES),
        ({"top_p": 1.0, "top_k": 2}, torch.tensor([0, 0.5, 0, 0.3])),
        # The three likeliest reach 0.95 between them, so the fourth is cut. The two likeliest reach only 0.8, so the third stays.
        ({"top_p": 0.9}, torch.tensor([0, 0.5, 0.15, 0.3])),
        ({"top_p": 1.0, "temperature": 2.0}, PROBABILITIES.sqrt()),
        ({"top_p": 1.0, "temperature": 0.5}, PROBABILITIES.square()),
    ],
)
def test_draws_follow_the_narrowed_distribution(settings: dict[str, Any], expected_odds: Tensor) -> None:
    draws = sample_next_token(LOGITS, GenerationConfigType(**settings))

    # 20,000 draws put a frequency within 0.015 of its probability.
    assert_close(torch.bincount(draws, minlength=4) / len(draws), expected_odds / expected_odds.sum(), rtol=0, atol=0.015)


@pytest.mark.parametrize("settings", [{"max_new_tokens": 0}, {"top_k": 0}, {"temperature": -0.1}, {"top_p": 0.0}, {"top_p": 1.1}])
def test_invalid_settings_are_rejected(settings: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        GenerationConfigType(**settings)
