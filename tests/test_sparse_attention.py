from functools import partial

import pytest
import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.masking_utils import build_selection_mask, create_compression_mask
from transformers.models.qwen4_moe import modeling_qwen4_moe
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
def test_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig, sequence_length: int, monkeypatch: pytest.MonkeyPatch) -> None:
    # Block scores tie often (many are exactly zero). The reference leaves ties to `topk` unless asked to be deterministic.
    monkeypatch.setattr(modeling_qwen4_moe, "select_topk_indices", partial(modeling_qwen4_moe.select_topk_indices, deterministic=True))
    theirs, ours = Qwen4MoeTextAttention(oracle_text_config, layer_idx=3), SparseAttention(text_config)
    share_random_weights(theirs, ours)
    states, cos, sin = random_inputs(text_config, sequence_length)
    token_counts = create_compression_mask(oracle_text_config, states, attention_mask=None)

    their_selection = build_selection_mask(theirs.indexer(states, (cos, sin), token_counts), sequence_length)
    their_output, _ = theirs(states, (cos, sin), token_counts)

    assert torch.equal(ours.indexer(states, cos, sin), their_selection)
    assert_close(ours(states, cos, sin), their_output)


def test_context_within_budget_gets_full_causal_attention(text_config: Qwen4TextConfigType) -> None:
    sequence_length = text_config.indexer_budget
    states, cos, sin = random_inputs(text_config, sequence_length)

    selection = SparseAttention(text_config).indexer(states, cos, sin)

    assert torch.equal(selection, torch.ones(sequence_length, sequence_length, dtype=torch.bool).tril().expand_as(selection))


# Every place within a block the future can start: block summaries are where it could leak.
@pytest.mark.parametrize("changed_from", [100, 101, 102, 103])
def test_ignores_future_tokens(text_config: Qwen4TextConfigType, changed_from: int) -> None:
    attention = SparseAttention(text_config)
    states, cos, sin = random_inputs(text_config, 150)
    changed = torch.cat((states[:, :changed_from], torch.randn_like(states[:, changed_from:])), dim=1)

    assert_close(attention(changed, cos, sin)[:, :changed_from], attention(states, cos, sin)[:, :changed_from])
