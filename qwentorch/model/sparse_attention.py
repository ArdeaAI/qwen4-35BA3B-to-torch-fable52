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

from qwentorch.model.rms_norm import RmsNorm
from qwentorch.model.rotary_embedding import apply_rotary_embedding
from qwentorch.types.model_config import Qwen4TextConfigType


class Indexer(nn.Module):
    """Chooses the tokens each query attends to.

    The choice is a top-k, so no gradient reaches these weights through the attention that uses it.
    """

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.heads = config.indexer_n_heads
        self.head_dim = config.indexer_head_dim
        self.block_size = config.indexer_compress_ratio
        self.blocks_per_query = config.indexer_budget // config.indexer_compress_ratio
        # One projection yields every query head and the single key head they share.
        self.index_qk_proj = nn.Linear(config.hidden_size, (self.heads + 1) * self.head_dim, bias=False)
        self.q_layernorm = RmsNorm(self.head_dim, config.rms_norm_eps)
        self.k_layernorm = RmsNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, states: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Selects tokens for every query.

        Args:
            states: (batch, sequence, hidden_size).
            cos: (batch, sequence, rotary_dim) from `RotaryEmbedding`.
            sin: Same shape as `cos`.

        Returns:
            (batch, sequence, sequence) booleans: whether the query (middle axis) attends to the token (last axis).
        """
        sequence = states.shape[1]
        block_count = sequence // self.block_size
        block_starts = slice(0, block_count * self.block_size, self.block_size)
        query, key = self.index_qk_proj(states).split([self.heads * self.head_dim, self.head_dim], dim=-1)
        query = apply_rotary_embedding(self.q_layernorm(query.unflatten(-1, (self.heads, self.head_dim))), cos, sin, heads_axis=2)

        # One key per finished block: the mean of its tokens' keys, positioned at the block's first token.
        block_key = key[:, : block_count * self.block_size].unflatten(1, (block_count, self.block_size)).float().mean(2).type_as(key)
        block_key = apply_rotary_embedding(self.k_layernorm(block_key).unsqueeze(2), cos[:, block_starts], sin[:, block_starts], heads_axis=2).squeeze(2)

        # A block scores by how much the query heads agree with its key; a head that disagrees adds nothing.
        scores = torch.einsum("bqhd,bkd->bqhk", query.float(), block_key.float()).relu().sum(2) / math.sqrt(self.head_dim)

        # A query can pick only blocks finished by the time it arrives, counting itself.
        position = torch.arange(sequence, device=states.device)
        finished_blocks = ((position + 1) // self.block_size)[:, None]
        finished = torch.arange(block_count, device=states.device) < finished_blocks
        # Scores tie often (the relu leaves many at exactly zero). The stable sort gives ties to the earlier block,
        # where `topk` would break them differently per device and per sequence length.
        best_first = scores.masked_fill(~finished, -torch.inf).argsort(dim=-1, descending=True, stable=True)
        selected_blocks = torch.zeros_like(scores, dtype=torch.bool).scatter(-1, best_first[..., : self.blocks_per_query], True) & finished
        selected = F.pad(selected_blocks.repeat_interleave(self.block_size, dim=-1), (0, sequence - block_count * self.block_size))

        # Its own unfinished block has no key to score yet, so it is always visible, on top of the budget.
        unfinished = (position >= finished_blocks * self.block_size) & (position <= position[:, None])
        return selected | unfinished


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

    def forward(self, states: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """Mixes each token with the past tokens selected for it.

        Args:
            states: (batch, sequence, hidden_size).
            cos: (batch, sequence, rotary_dim) from `RotaryEmbedding`.
            sin: Same shape as `cos`.

        Returns:
            (batch, sequence, hidden_size).
        """
        query, gate = self.q_proj(states).unflatten(-1, (self.heads, 2 * self.head_dim)).chunk(2, dim=-1)
        key = self.k_proj(states).unflatten(-1, (-1, self.head_dim))
        value = self.v_proj(states).unflatten(-1, (-1, self.head_dim))
        query = apply_rotary_embedding(self.q_norm(query), cos, sin, heads_axis=2)
        key = apply_rotary_embedding(self.k_norm(key), cos, sin, heads_axis=2)

        attended = F.scaled_dot_product_attention(
            query.transpose(1, 2),
            key.transpose(1, 2).repeat_interleave(self.queries_per_key, dim=1),
            value.transpose(1, 2).repeat_interleave(self.queries_per_key, dim=1),
            attn_mask=self.indexer(states, cos, sin).unsqueeze(1),
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.o_proj(attended.transpose(1, 2).flatten(-2) * gate.flatten(-2).sigmoid())
