import pytest
import torch
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRotaryEmbedding, apply_rotary_pos_emb

from qwentorch.model.rotary_embedding import RotaryEmbedding, apply_rotary_embedding
from qwentorch.types.model_config import Qwen4TextConfigType


def test_angles_match_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig) -> None:
    # Different positions on each of the time, height, width axes, as image tokens have.
    position_ids = torch.randint(0, 4096, (3, 2, 10))

    their_cos, their_sin = Qwen4MoeTextRotaryEmbedding(oracle_text_config)(torch.empty(1), position_ids)
    our_cos, our_sin = RotaryEmbedding(text_config)(position_ids)

    assert_close(our_cos, their_cos)
    assert_close(our_sin, their_sin)


@pytest.mark.parametrize(("heads_axis", "shape"), [(1, (2, 4, 10, 64)), (2, (2, 10, 4, 64))])
def test_rotation_matches_reference(heads_axis: int, shape: tuple[int, ...]) -> None:
    states, cos, sin = torch.randn(shape), torch.randn(2, 10, 16), torch.randn(2, 10, 16)

    theirs = apply_rotary_pos_emb(states, cos=cos, sin=sin, unsqueeze_dim=heads_axis)

    assert_close(apply_rotary_embedding(states, cos, sin, heads_axis), theirs)
