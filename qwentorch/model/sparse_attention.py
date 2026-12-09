"""Qwen Sparse Attention: an indexer picks which past tokens each query attends to; the sequence mixer in every 4th layer.

Tokens are grouped into blocks of `indexer_compress_ratio`. The indexer, a small attention of its own, summarizes every
finished block as one key, scores those keys against each query, and keeps the best `indexer_budget` tokens' worth of blocks.
The full-size attention then sees only those tokens, plus the query's own unfinished block.

Selection is expressed here as a mask over ordinary dense attention. The saving a fixed budget buys (attention cost
per query that stops growing with context) needs a kernel that gathers the selected tokens instead.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.decoding_cache import IndexerStateType, SparseAttentionStateType
from qwentorch.model.rms_norm import RmsNorm
from qwentorch.model.rotary_embedding import apply_rotary_embedding
from qwentorch.types.indexer_trace import IndexerTraceType
from qwentorch.types.model_config import Qwen4TextConfigType


class Indexer(nn.Module):
    """Chooses the tokens each query attends to.

    The choice is a top-k, so no gradient reaches these weights through the attention that uses it.
    They learn by imitation instead: `indexer_imitation_loss` pulls the scores toward the attention each block ends up drawing.
    """

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.heads = config.indexer_n_heads
        self.head_dim = config.indexer_head_dim
        self.block_size = config.indexer_compress_ratio
        self.blocks_per_query = config.indexer_budget // config.indexer_compress_ratio
        self.rotary_dim = int(config.head_dim * config.rope_parameters.partial_rotary_factor)
        # Lifts the budget. Training starts this way, so the indexer first sees where unrestricted attention looks.
        self.selects_every_block = False
        # One projection yields every query head and the single key head they share.
        self.index_qk_proj = nn.Linear(config.hidden_size, (self.heads + 1) * self.head_dim, bias=False)
        self.q_layernorm = RmsNorm(self.head_dim, config.rms_norm_eps)
        self.k_layernorm = RmsNorm(self.head_dim, config.rms_norm_eps)

    def initial_state(self, batch_size: int) -> IndexerStateType:
        """The state before any token: no blocks, finished or open."""
        weight = self.index_qk_proj.weight
        return IndexerStateType(
            block_keys=weight.new_zeros(batch_size, 0, self.head_dim),
            open_block_keys=weight.new_zeros(batch_size, 0, self.head_dim),
            open_block_cos=weight.new_zeros(batch_size, 0, self.rotary_dim),
            open_block_sin=weight.new_zeros(batch_size, 0, self.rotary_dim),
        )

    def forward(self, states: Tensor, cos: Tensor, sin: Tensor, state: IndexerStateType | None = None) -> tuple[Tensor, Tensor]:
        """Selects tokens for every query.

        Args:
            states: (batch, sequence, hidden_size): the tokens that follow those `state` has seen.
            cos: (batch, sequence, rotary_dim) from `RotaryEmbedding`.
            sin: Same shape as `cos`.
            state: Updated in place. Omitted, the tokens start a sequence.

        Returns:
            (batch, sequence, tokens so far) booleans: whether the query (middle axis) attends to the token (last axis).
            Then (batch, sequence, blocks): the score of each block a query selected, -inf for the rest.
        """
        if state is None:
            state = self.initial_state(states.shape[0])
        # Detached, so the imitation loss teaches the indexer without also reshaping the states it reads.
        query, key = self.index_qk_proj(states.detach()).split([self.heads * self.head_dim, self.head_dim], dim=-1)
        query = apply_rotary_embedding(self.q_layernorm(query.unflatten(-1, (self.heads, self.head_dim))), cos, sin, heads_axis=2)

        # One key per finished block: the mean of its tokens' keys, positioned at the block's first token.
        open_keys, open_cos, open_sin = (torch.cat(pair, dim=1) for pair in ((state.open_block_keys, key), (state.open_block_cos, cos), (state.open_block_sin, sin)))
        closing = open_keys.shape[1] // self.block_size * self.block_size
        block_starts = slice(0, closing, self.block_size)
        block_key = open_keys[:, :closing].unflatten(1, (-1, self.block_size)).float().mean(2).type_as(key)
        block_key = apply_rotary_embedding(self.k_layernorm(block_key).unsqueeze(2), open_cos[:, block_starts], open_sin[:, block_starts], heads_axis=2).squeeze(2)
        seen_before = (state.block_keys.shape[1] * self.block_size) + state.open_block_keys.shape[1]
        state.block_keys = block_key = torch.cat((state.block_keys, block_key), dim=1)
        state.open_block_keys, state.open_block_cos, state.open_block_sin = open_keys[:, closing:], open_cos[:, closing:], open_sin[:, closing:]
        sequence, block_count = seen_before + states.shape[1], block_key.shape[1]

        # A block scores by how much the query heads agree with its key; a head that disagrees adds nothing.
        scores = torch.einsum("bqhd,bkd->bqhk", query.float(), block_key.float()).relu().sum(2) / math.sqrt(self.head_dim)

        # A query can pick only blocks finished by the time it arrives, counting itself.
        position = torch.arange(sequence, device=states.device)
        query_position = position[seen_before:, None]
        finished_blocks = (query_position + 1) // self.block_size
        finished = torch.arange(block_count, device=states.device) < finished_blocks
        # Scores tie often (the relu leaves many at exactly zero). The stable sort gives ties to the earlier block,
        # where `topk` would break them differently per device and per sequence length.
        best_first = scores.masked_fill(~finished, -torch.inf).argsort(dim=-1, descending=True, stable=True)
        blocks_per_query = block_count if self.selects_every_block else self.blocks_per_query
        selected_blocks = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, best_first[..., :blocks_per_query], True) & finished
        selected = F.pad(selected_blocks.repeat_interleave(self.block_size, dim=-1), (0, sequence - block_count * self.block_size))

        # Its own unfinished block has no key to score yet, so it is always visible, on top of the budget.
        unfinished = (position >= finished_blocks * self.block_size) & (position <= query_position)
        return selected | unfinished, scores.masked_fill(~selected_blocks, -torch.inf)


class SparseAttention(nn.Module):
    """Attention over the tokens its indexer selects, with shared key/value heads and a learned gate on the output."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.heads = config.num_attention_heads
        self.head_dim = config.head_dim
        self.queries_per_key = config.num_attention_heads // config.num_key_value_heads
        self.dropout = config.attention_dropout
        # Twice the width a query needs: the second half of each head gates that head's output.
        self.q_proj = nn.Linear(config.hidden_size, self.heads * self.head_dim * 2, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = RmsNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RmsNorm(self.head_dim, config.rms_norm_eps)
        self.indexer = Indexer(config)

    def initial_state(self, batch_size: int) -> SparseAttentionStateType:
        """The state before any token: nothing to attend to yet."""
        no_tokens = self.k_proj.weight.new_zeros(batch_size, 0, self.heads // self.queries_per_key, self.head_dim)
        return SparseAttentionStateType(keys=no_tokens, values=no_tokens, indexer=self.indexer.initial_state(batch_size))

    def forward(
        self, states: Tensor, cos: Tensor, sin: Tensor, state: SparseAttentionStateType | None = None, reused_trace: IndexerTraceType | None = None
    ) -> tuple[Tensor, IndexerTraceType]:
        """Mixes each token with the past tokens selected for it.

        Args:
            states: (batch, sequence, hidden_size): the tokens that follow those `state` has seen.
            cos: (batch, sequence, rotary_dim) from `RotaryEmbedding`.
            sin: Same shape as `cos`.
            state: Updated in place. Omitted, the tokens start a sequence.
            reused_trace: An earlier pass's trace over the same positions. Given, each query attends where that pass's indexer pointed, and the indexer does not run.

        Returns:
            (batch, sequence, hidden_size), and what the indexer needs to learn from this pass.
        """
        if state is None:
            state = self.initial_state(states.shape[0])
        query, gate = self.q_proj(states).unflatten(-1, (self.heads, 2 * self.head_dim)).chunk(2, dim=-1)
        key = self.k_proj(states).unflatten(-1, (-1, self.head_dim))
        value = self.v_proj(states).unflatten(-1, (-1, self.head_dim))
        query = apply_rotary_embedding(self.q_norm(query), cos, sin, heads_axis=2)
        # Keys keep the rotation of the position they were made at, so earlier ones are reused as they are.
        state.keys = key = torch.cat((state.keys, apply_rotary_embedding(self.k_norm(key), cos, sin, heads_axis=2)), dim=1)
        state.values = value = torch.cat((state.values, value), dim=1)

        is_visible, block_scores = self.indexer(states, cos, sin, state.indexer) if reused_trace is None else (reused_trace.is_visible, reused_trace.block_scores)
        # (batch, heads, query, key): several query heads read each key/value head.
        scores = torch.einsum("bqhd,bkhd->bhqk", query, key.repeat_interleave(self.queries_per_key, dim=2)) / math.sqrt(self.head_dim)
        weights = scores.masked_fill(~is_visible.unsqueeze(1), -torch.inf).softmax(-1)
        attended = torch.einsum("bhqk,bkhd->bqhd", F.dropout(weights, self.dropout, self.training), value.repeat_interleave(self.queries_per_key, dim=2))
        output = self.o_proj(attended.flatten(-2) * gate.flatten(-2).sigmoid())

        # A block counts by its most attended token, heads added up: one token worth reading makes its block worth selecting.
        block_count, block_size = block_scores.shape[-1], self.indexer.block_size
        block_attention = weights.detach().sum(1)[..., : block_count * block_size].unflatten(-1, (block_count, block_size)).amax(-1)
        return output, IndexerTraceType(is_visible=is_visible, block_scores=block_scores, block_attention=block_attention)
