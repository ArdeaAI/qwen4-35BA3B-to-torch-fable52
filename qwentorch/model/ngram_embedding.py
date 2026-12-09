"""Hashed bigram/trigram embedding, gated into the residual streams at one early layer."""

import math
from collections.abc import Iterator
from itertools import accumulate, count, islice

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.causal_convolution import CausalConvolution
from qwentorch.model.decoding_cache import PerLayerEmbeddingStateType
from qwentorch.model.rms_norm import RmsNorm
from qwentorch.types.model_config import Qwen4TextConfigType

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15


def _splitmix64(value: int) -> int:
    """One step of the SplitMix64 generator: scrambles a counter into a well-mixed 64-bit integer."""
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def _hash_multipliers(config: Qwen4TextConfigType, ple_layer_index: int) -> Tensor:
    """One odd multiplier per position in an n-gram, small enough that `token_id * multiplier` stays within int64."""
    half_bound = ((1 << 63) - 1) // config.vocab_size // 2
    base_seed = config.seed + 10007 * ple_layer_index
    return torch.tensor([2 * (_splitmix64((base_seed + _SPLITMIX_GAMMA * (position + 1)) & _MASK64) % half_bound) + 1 for position in range(config.ngram_size)])


def _primes_from(start: int) -> Iterator[int]:
    return (value for value in count(max(start, 2)) if all(value % divisor for divisor in range(2, math.isqrt(value) + 1)))


class NGramEmbedding(nn.Module):
    """Embeds each token's bigram and trigram (the token with the one or two before it) by hashing them into one large table.

    Every n-gram is looked up `heads_per_ngram` times. Each head hashes into its own prime-sized slice of the table,
    so two n-grams that collide in one head rarely collide in the rest. N-grams never reach across an EOS token.
    """

    layer_multipliers: Tensor
    ngram_heads_vocab_sizes: Tensor
    ngram_heads_offsets: Tensor

    def __init__(self, config: Qwen4TextConfigType, ple_layer_index: int) -> None:
        super().__init__()
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.heads_per_ngram
        self.eos_token_id = config.eos_token_id
        head_count = (config.ngram_size - 1) * config.heads_per_ngram
        # Every embedding layer takes the next `head_count` primes, so no two heads in the model share a slice size.
        head_sizes = list(islice(_primes_from(config.ngram_vocab_size_base), ple_layer_index * head_count, (ple_layer_index + 1) * head_count))
        slice_starts = list(accumulate(head_sizes, initial=0))
        table_rows = math.ceil(slice_starts[-1] / config.make_ngram_vocab_size_divisible_by) * config.make_ngram_vocab_size_divisible_by

        # Derived from the config, yet saved in the checkpoint, so they are persistent buffers under the checkpoint's names.
        self.register_buffer("layer_multipliers", _hash_multipliers(config, ple_layer_index))
        self.register_buffer("ngram_heads_vocab_sizes", torch.tensor(head_sizes))
        self.register_buffer("ngram_heads_offsets", torch.tensor(slice_starts[:-1]))
        self.ngram_embedding = nn.Embedding(table_rows, config.ple_embed_dim // head_count)

    def forward(self, token_ids: Tensor, previous_token_ids: Tensor) -> Tensor:
        """Looks up every head of every n-gram.

        Args:
            token_ids: (batch, sequence).
            previous_token_ids: (batch, ngram_size - 1): the tokens just before them, EOS where there are none.

        Returns:
            (batch, sequence, ple_embed_dim): the heads' embeddings, concatenated.
        """
        context = torch.cat((previous_token_ids, token_ids), dim=1)
        lead = previous_token_ids.shape[1]
        mixed = token_ids * self.layer_multipliers[0]
        crossed_eos = torch.zeros_like(token_ids, dtype=torch.bool)
        rows = []
        for back in range(1, self.ngram_size):
            # The token `back` places earlier, or EOS once the walk back has crossed an EOS.
            previous = context[:, lead - back : context.shape[1] - back].masked_fill(crossed_eos, self.eos_token_id)
            crossed_eos = previous == self.eos_token_id
            mixed = mixed ^ (previous * self.layer_multipliers[back])
            heads = slice((back - 1) * self.heads_per_ngram, back * self.heads_per_ngram)
            rows.append(mixed.unsqueeze(-1) % self.ngram_heads_vocab_sizes[heads] + self.ngram_heads_offsets[heads])
        return self.ngram_embedding(torch.cat(rows, dim=-1)).flatten(-2)


class PerLayerEmbedding(nn.Module):
    """Offers n-gram features to every residual stream: local word context, handed over before any mixer has to compute it.

    Each stream takes as much of the n-gram value as it agrees with a key made from the same embedding.
    A short causal convolution then spreads what was taken over the following tokens.
    """

    def __init__(self, config: Qwen4TextConfigType, ple_layer_index: int) -> None:
        super().__init__()
        self.stream_count = config.hc_count
        self.hidden_size = config.hidden_size
        streams_size = config.hc_count * config.hidden_size
        self.ple_embedding = NGramEmbedding(config, ple_layer_index)
        self.key_proj = nn.Linear(config.ple_embed_dim, streams_size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, config.hidden_size, bias=False)
        self.norm_key = RmsNorm(streams_size, config.rms_norm_eps, group_size=config.hidden_size)
        self.norm_query = RmsNorm(streams_size, config.rms_norm_eps, group_size=config.hidden_size)
        self.norm_conv = RmsNorm(streams_size, config.rms_norm_eps, group_size=config.hidden_size)
        # Taps one n-gram apart. The weights start at zero: n-gram features start out unspread.
        self.conv1d = CausalConvolution(streams_size, config.ple_conv_kernel_size, dilation=config.ngram_size, std=0.0)

    def initial_state(self, batch_size: int) -> PerLayerEmbeddingStateType:
        """The state before any token: EOS where an n-gram would reach back past the start, and nothing for the convolution to look back on."""
        previous_token_ids = torch.full((batch_size, self.ple_embedding.ngram_size - 1), self.ple_embedding.eos_token_id, device=self.conv1d.weight.device)
        return PerLayerEmbeddingStateType(previous_token_ids=previous_token_ids, convolution_window=self.conv1d.initial_window(batch_size))

    def forward(self, streams: Tensor, token_ids: Tensor, state: PerLayerEmbeddingStateType | None = None) -> Tensor:
        """Computes what to add to the streams.

        Args:
            streams: (batch, sequence, hc_count * hidden_size): the tokens that follow those `state` has seen.
            token_ids: (batch, sequence).
            state: Updated in place. Omitted, the tokens start a sequence.

        Returns:
            The addition, shaped like `streams`.
        """
        if state is None:
            state = self.initial_state(streams.shape[0])
        embeddings = self.ple_embedding(token_ids, state.previous_token_ids)
        key = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.stream_count, -1))
        query = self.norm_query(streams).unflatten(-1, (self.stream_count, -1))
        agreement = (key * query).sum(-1, keepdim=True) / math.sqrt(self.hidden_size)
        # A signed square root tempers strong agreement before the sigmoid.
        gate = torch.sigmoid(agreement.abs().clamp_min(1e-6).sqrt() * agreement.sign())
        taken = (gate * self.value_proj(embeddings).unsqueeze(-2)).flatten(-2)
        spread, state.convolution_window = self.conv1d(self.norm_conv(taken).transpose(1, 2), state.convolution_window)

        seen = torch.cat((state.previous_token_ids, token_ids), dim=1)
        state.previous_token_ids = seen[:, seen.shape[1] - state.previous_token_ids.shape[1] :]
        return taken + F.silu(spread).transpose(1, 2)
