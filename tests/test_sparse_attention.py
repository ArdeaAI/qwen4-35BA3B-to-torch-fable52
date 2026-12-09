import pytest
import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.masking_utils import build_selection_mask, create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextAttention

from qwentorch.model.rotary_embedding import RotaryEmbedding
from qwentorch.model.sparse_attention import SparseAttention
from qwentorch.types.model_config import Qwen4TextConfigType
from tests.oracle import share_random_weights


def random_inputs(text_config: Qwen4TextConfigType, sequence_length: int) -> tuple[Tensor, Tensor, Tensor]:
    """States, plus the cosines and sines of plain text positions."""
    cos, sin = RotaryEmbedding(text_config)(torch.arange(sequence_length).expand(3, 2, -1))
    return torch.randn(2, sequence_length, text_config.hidden_size), cos, sin


# 3 tokens: no block has finished. 150: more than the budget, so the selection is truly sparse, and the last block is unfinished.
@pytest.mark.parametrize("sequence_length", [3, 150])
def test_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig, sequence_length: int) -> None:
    theirs, ours = Qwen4MoeTextAttention(oracle_text_config, layer_idx=3), SparseAttention(text_config)
    share_random_weights(theirs, ours)
    states, cos, sin = random_inputs(text_config, sequence_length)
    token_counts = create_compression_mask(oracle_text_config, states, attention_mask=None)

    their_selection = build_selection_mask(theirs.indexer(states, (cos, sin), token_counts), sequence_length)
    their_output, their_weights = theirs(states, (cos, sin), token_counts)
    our_output, trace = ours(states, cos, sin)

    assert torch.equal(trace.is_visible, their_selection)
    assert_close(our_output, their_output)
    # The trace: a block's attention is its most attended token's, heads added up, and only the blocks a query selected keep a score.
    block_size, block_count = text_config.indexer_compress_ratio, sequence_length // text_config.indexer_compress_ratio
    finished = torch.arange(block_count) < ((torch.arange(sequence_length) + 1) // block_size)[:, None]
    assert_close(trace.block_attention, their_weights.sum(1)[..., : block_count * block_size].unflatten(-1, (block_count, block_size)).amax(-1))
    assert torch.equal(trace.block_scores.isfinite(), their_selection[..., : block_count * block_size : block_size] & finished)


# A context within the budget, and a longer one with the budget lifted.
@pytest.mark.parametrize(("sequence_length", "selects_every_block"), [(64, False), (150, True)])
def test_without_a_binding_budget_attention_is_fully_causal(text_config: Qwen4TextConfigType, sequence_length: int, selects_every_block: bool) -> None:
    attention = SparseAttention(text_config)
    attention.indexer.selects_every_block = selects_every_block
    states, cos, sin = random_inputs(text_config, sequence_length)

    selection, _ = attention.indexer(states, cos, sin)

    assert torch.equal(selection, torch.ones(sequence_length, sequence_length, dtype=torch.bool).tril().expand_as(selection))


# Every place within a block the future can start: block summaries are where it could leak.
@pytest.mark.parametrize("changed_from", [100, 101, 102, 103])
def test_ignores_future_tokens(text_config: Qwen4TextConfigType, changed_from: int) -> None:
    attention = SparseAttention(text_config)
    states, cos, sin = random_inputs(text_config, 150)
    changed = torch.cat((states[:, :changed_from], torch.randn_like(states[:, changed_from:])), dim=1)

    assert_close(attention(changed, cos, sin)[0][:, :changed_from], attention(states, cos, sin)[0][:, :changed_from])


def test_fed_in_pieces_equals_fed_whole(text_config: Qwen4TextConfigType, cuts: list[int]) -> None:
    attention = SparseAttention(text_config)
    states, cos, sin = random_inputs(text_config, 150)
    state = attention.initial_state(batch_size=2)

    pieces = [attention(*piece, state) for piece in zip(states.split(cuts, dim=1), cos.split(cuts, dim=1), sin.split(cuts, dim=1), strict=True)]
    whole_output, whole_trace = attention(states, cos, sin)

    assert_close(torch.cat([output for output, _ in pieces], dim=1), whole_output)
    # The last piece's queries see every block, like the whole's last queries.
    _, last_trace = pieces[-1]
    assert_close(last_trace.block_scores, whole_trace.block_scores[:, -cuts[-1] :])
    assert_close(last_trace.block_attention, whole_trace.block_attention[:, -cuts[-1] :])


def test_a_reused_trace_stands_in_for_the_indexer(text_config: Qwen4TextConfigType, monkeypatch: pytest.MonkeyPatch) -> None:
    attention = SparseAttention(text_config)
    states, cos, sin = random_inputs(text_config, 150)
    other_states = torch.randn_like(states)
    _, trace = attention(states, cos, sin)

    own_output, own_trace = attention(other_states, cos, sin)
    reused_output, reused_trace = attention(other_states, cos, sin, reused_trace=trace)

    assert not torch.equal(own_trace.is_visible, trace.is_visible) and not torch.allclose(reused_output, own_output)
    assert torch.equal(reused_trace.is_visible, trace.is_visible) and torch.equal(reused_trace.block_scores, trace.block_scores)
    monkeypatch.setattr(attention.indexer, "forward", lambda *_: (trace.is_visible, trace.block_scores))
    assert_close(reused_output, attention(other_states, cos, sin)[0])
