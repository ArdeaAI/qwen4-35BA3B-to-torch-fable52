import pytest
import torch
from torch.testing import assert_close
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNorm

from qwentorch.model.rms_norm import RmsNorm
from tests.oracle import share_random_weights


@pytest.mark.parametrize("group_size", [None, 16])
def test_matches_reference(group_size: int | None) -> None:
    theirs = Qwen4MoeTextRMSNorm(64, group_size=group_size, eps=1e-6)
    ours = RmsNorm(64, eps=1e-6, group_size=group_size)
    share_random_weights(theirs, ours)

    states = torch.randn(2, 5, 64)
    assert_close(ours(states), theirs(states))
