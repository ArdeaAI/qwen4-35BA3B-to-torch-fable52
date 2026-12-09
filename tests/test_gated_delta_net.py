from collections.abc import Callable

import pytest
import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedDeltaNet, torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule

from qwentorch.model.gated_delta_net import GatedDeltaNet, chunked_gated_delta_rule, recurrent_gated_delta_rule
from qwentorch.types.model_config import Qwen4TextConfigType
from tests.oracle import share_random_weights

# Not a multiple of the chunk size, so the chunked rule has to pad, and long enough to span several chunks.
SEQUENCE_LENGTH = 150


def random_rule_inputs() -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Query, key, value, log decay, write strength, initial state: two key heads serving four value heads, starting from a non-empty memory."""
    return (
        torch.randn(2, SEQUENCE_LENGTH, 2, 8),
        torch.randn(2, SEQUENCE_LENGTH, 2, 8),
        torch.randn(2, SEQUENCE_LENGTH, 4, 6),
        -torch.rand(2, SEQUENCE_LENGTH, 4),
        torch.rand(2, SEQUENCE_LENGTH, 4),
        torch.randn(2, 4, 8, 6),
    )


def test_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig) -> None:
    theirs, ours = Qwen4MoeTextGatedDeltaNet(oracle_text_config, layer_idx=0), GatedDeltaNet(text_config)
    share_random_weights(theirs, ours)
    states = torch.randn(2, SEQUENCE_LENGTH, text_config.hidden_size)

    assert_close(ours(states), theirs(states))


@pytest.mark.parametrize(("our_rule", "their_rule"), [(chunked_gated_delta_rule, torch_chunk_gated_delta_rule), (recurrent_gated_delta_rule, torch_recurrent_gated_delta_rule)])
def test_rule_matches_reference(our_rule: Callable[..., tuple[Tensor, Tensor]], their_rule: Callable[..., tuple[Tensor, Tensor]]) -> None:
    query, key, value, log_decay, write_strength, initial_state = random_rule_inputs()

    their_output, their_state = their_rule(query, key, value, g=log_decay, beta=write_strength, initial_state=initial_state, output_final_state=True, use_qk_l2norm_in_kernel=True)
    our_output, our_state = our_rule(query, key, value, log_decay, write_strength, initial_state)

    assert_close(our_output, their_output)
    assert_close(our_state, their_state)


def test_chunked_rule_equals_recurrent_rule() -> None:
    inputs = random_rule_inputs()

    chunked_output, chunked_state = chunked_gated_delta_rule(*inputs)
    recurrent_output, recurrent_state = recurrent_gated_delta_rule(*inputs)

    # Two different orders of float32 arithmetic over 150 steps: equal up to rounding.
    assert_close(chunked_output, recurrent_output, rtol=1e-4, atol=1e-5)
    assert_close(chunked_state, recurrent_state, rtol=1e-4, atol=1e-5)


def test_fed_in_pieces_equals_fed_whole(text_config: Qwen4TextConfigType, cuts: list[int]) -> None:
    net = GatedDeltaNet(text_config)
    states = torch.randn(2, SEQUENCE_LENGTH, text_config.hidden_size)
    state = net.initial_state(batch_size=2)

    pieces = [net(piece, state) for piece in states.split(cuts, dim=1)]

    # A single token takes the recurrent rule, anything longer the chunked one: equal up to rounding.
    assert_close(torch.cat(pieces, dim=1), net(states), rtol=1e-4, atol=1e-5)
