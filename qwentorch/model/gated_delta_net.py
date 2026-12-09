"""Gated DeltaNet linear attention: the sequence mixer in 3 of every 4 layers.

Each head keeps a small associative memory, a (key_dim, value_dim) matrix that maps keys to values. Per token it:

1. forgets: the whole memory decays by a learned, input-dependent factor;
2. writes: stores the token's value under its key, but only the part the memory got wrong (the delta rule);
3. reads: looks up the token's query.

The memory has a fixed size however long the sequence, which is what makes the cost linear in sequence length.
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.activations import ACTIVATIONS
from qwentorch.model.causal_convolution import CausalConvolution
from qwentorch.model.decoding_cache import GatedDeltaNetStateType
from qwentorch.model.rms_norm import GatedRmsNorm
from qwentorch.types.model_config import Qwen4TextConfigType


def _prepare(query: Tensor, key: Tensor, value: Tensor, log_decay: Tensor, write_strength: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Brings the rule's inputs to float32, heads before sequence, with unit-length keys and scaled unit-length queries."""
    # There are fewer key heads than value heads: each query/key head serves several consecutive value heads.
    value_heads_per_key_head = value.shape[2] // key.shape[2]
    query, key = query.repeat_interleave(value_heads_per_key_head, dim=2), key.repeat_interleave(value_heads_per_key_head, dim=2)
    query, key, value, log_decay, write_strength = (tensor.transpose(1, 2).float() for tensor in (query, key, value, log_decay, write_strength))
    query, key = (tensor * torch.rsqrt(tensor.pow(2).sum(-1, keepdim=True) + 1e-6) for tensor in (query, key))
    return query * query.shape[-1] ** -0.5, key, value, log_decay, write_strength


def recurrent_gated_delta_rule(query: Tensor, key: Tensor, value: Tensor, log_decay: Tensor, write_strength: Tensor, initial_state: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """The gated delta rule one token at a time: its definition, and the form used when generating.

    Args:
        query: (batch, sequence, key_heads, key_head_dim).
        key: Same shape as `query`.
        value: (batch, sequence, value_heads, value_head_dim).
        log_decay: (batch, sequence, value_heads), at most 0. The memory is multiplied by its exponential.
        write_strength: (batch, sequence, value_heads) in (0, 1). 0 writes nothing, 1 overwrites what the key held.
        initial_state: (batch, value_heads, key_head_dim, value_head_dim) memory to start from. Empty if omitted.

    Returns:
        What each token read, (batch, sequence, value_heads, value_head_dim), and the memory after the last token.
    """
    output_dtype = query.dtype
    query, key, value, log_decay, write_strength = _prepare(query, key, value, log_decay, write_strength)
    state = value.new_zeros(*value.shape[:2], key.shape[-1], value.shape[-1]) if initial_state is None else initial_state.float()

    outputs = []
    for step in range(query.shape[2]):
        step_query, step_key, step_value = query[:, :, step], key[:, :, step], value[:, :, step]
        state = state * log_decay[:, :, step].exp()[..., None, None]
        recalled = (state * step_key.unsqueeze(-1)).sum(dim=-2)
        correction = (step_value - recalled) * write_strength[:, :, step].unsqueeze(-1)
        state = state + step_key.unsqueeze(-1) * correction.unsqueeze(-2)
        outputs.append((state * step_query.unsqueeze(-1)).sum(dim=-2))
    return torch.stack(outputs, dim=1).to(output_dtype), state


def chunked_gated_delta_rule(
    query: Tensor, key: Tensor, value: Tensor, log_decay: Tensor, write_strength: Tensor, initial_state: Tensor | None = None, chunk_size: int = 64
) -> tuple[Tensor, Tensor]:
    """The same rule a chunk of tokens at a time: the form used when the whole sequence is known. Same arguments and results.

    Within a chunk, token i's correction depends on the earlier corrections j < i:

        correction_i + sum_j strength_i (key_i . key_j) decay(j to i) correction_j = strength_i (value_i - key_i . decayed start-of-chunk memory)

    That is a unit lower-triangular system in the corrections, so one triangular solve replaces the token loop.
    Only the hand-off of the memory from chunk to chunk stays sequential.
    """
    output_dtype, sequence_length = query.dtype, query.shape[1]
    query, key, value, log_decay, write_strength = _prepare(query, key, value, log_decay, write_strength)
    state = value.new_zeros(*value.shape[:2], key.shape[-1], value.shape[-1]) if initial_state is None else initial_state.float()

    # Pad to whole chunks. A zero key with zero write strength and zero log decay leaves the memory untouched.
    padding = -sequence_length % chunk_size
    query, key, value = (F.pad(tensor, (0, 0, 0, padding)).unflatten(2, (-1, chunk_size)) for tensor in (query, key, value))
    log_decay, write_strength = (F.pad(tensor, (0, padding)).unflatten(2, (-1, chunk_size)) for tensor in (log_decay, write_strength))

    # decay_between[i, j] = how much something written at j has faded by i. Zero where j is in i's future.
    decay_so_far = log_decay.cumsum(dim=-1)
    future = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    decay_between = (decay_so_far.unsqueeze(-1) - decay_so_far.unsqueeze(-2)).masked_fill(future, float("-inf")).exp()

    weighted_key, weighted_value = key * write_strength.unsqueeze(-1), value * write_strength.unsqueeze(-1)
    system = (weighted_key @ key.transpose(-1, -2)) * decay_between
    corrections_on_empty_memory = torch.linalg.solve_triangular(system, weighted_value, upper=False, unitriangular=True)
    memory_readout = torch.linalg.solve_triangular(system, weighted_key * decay_so_far.exp().unsqueeze(-1), upper=False, unitriangular=True)

    attention_within_chunk = (query @ key.transpose(-1, -2)) * decay_between
    query_at_chunk_start = query * decay_so_far.exp().unsqueeze(-1)
    key_at_chunk_end = key * (decay_so_far[..., -1:] - decay_so_far).exp().unsqueeze(-1)
    chunk_decay = decay_so_far[..., -1].exp()[..., None, None]

    outputs = []
    for chunk in range(query.shape[2]):
        corrections = corrections_on_empty_memory[:, :, chunk] - memory_readout[:, :, chunk] @ state
        outputs.append(query_at_chunk_start[:, :, chunk] @ state + attention_within_chunk[:, :, chunk] @ corrections)
        state = state * chunk_decay[:, :, chunk] + key_at_chunk_end[:, :, chunk].transpose(-1, -2) @ corrections
    return torch.cat(outputs, dim=2)[:, :, :sequence_length].transpose(1, 2).to(output_dtype), state


class GatedDeltaNet(nn.Module):
    """Projects hidden states into the delta rule's inputs, runs the rule, then gates and projects what was read."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.value_heads = value_heads = config.linear_num_value_heads
        self.key_head_dim, self.value_head_dim = config.linear_key_head_dim, config.linear_value_head_dim
        self.key_dim, self.value_dim = config.linear_num_key_heads * self.key_head_dim, value_heads * self.value_head_dim
        qkv_dim = 2 * self.key_dim + self.value_dim

        self.in_proj_qkv = nn.Linear(config.hidden_size, qkv_dim, bias=False)
        # A little local context for queries, keys and values before the recurrence.
        self.conv1d = CausalConvolution(qkv_dim, config.linear_conv_kernel_dim, dilation=1, std=config.initializer_range)
        self.activation = ACTIVATIONS[config.hidden_act]

        self.in_proj_b = nn.Linear(config.hidden_size, value_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, value_heads, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(value_heads))
        # Decay rates start spread over three orders of magnitude, so heads begin with different memory spans.
        self.A_log = nn.Parameter(torch.empty(value_heads).uniform_(0.01, 16).log())

        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.norm = GatedRmsNorm(self.value_head_dim, eps=config.rms_norm_eps, activation=config.output_gate_type)
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)

    def initial_state(self, batch_size: int) -> GatedDeltaNetStateType:
        """The state before any token: an empty memory, and nothing for the convolution to look back on."""
        memory = self.conv1d.weight.new_zeros(batch_size, self.value_heads, self.key_head_dim, self.value_head_dim, dtype=torch.float)
        return GatedDeltaNetStateType(convolution_window=self.conv1d.initial_window(batch_size), memory=memory)

    def forward(self, states: Tensor, state: GatedDeltaNetStateType | None = None) -> Tensor:
        """Mixes each token with what the memory holds of the tokens before it.

        Args:
            states: (batch, sequence, hidden_size): the tokens that follow those `state` has seen.
            state: Updated in place. Omitted, the tokens start a sequence.

        Returns:
            (batch, sequence, hidden_size).
        """
        if state is None:
            state = self.initial_state(states.shape[0])
        qkv, state.convolution_window = self.conv1d(self.in_proj_qkv(states).transpose(1, 2), state.convolution_window)
        query, key, value = self.activation(qkv).transpose(1, 2).split([self.key_dim, self.key_dim, self.value_dim], dim=-1)

        write_strength = self.in_proj_b(states).sigmoid()
        # float(): exp(A_log) can overflow in half precision.
        log_decay = -self.A_log.float().exp() * F.softplus(self.in_proj_a(states).float() + self.dt_bias)

        # A single token is one step of the recurrence. A whole sequence goes a chunk at a time.
        rule = recurrent_gated_delta_rule if states.shape[1] == 1 else chunked_gated_delta_rule
        read, state.memory = rule(
            query.unflatten(-1, (-1, self.key_head_dim)),
            key.unflatten(-1, (-1, self.key_head_dim)),
            value.unflatten(-1, (-1, self.value_head_dim)),
            log_decay,
            write_strength,
            state.memory,
        )
        output_gate = self.in_proj_z(states).unflatten(-1, (-1, self.value_head_dim))
        return self.out_proj(self.norm(read, output_gate).flatten(-2))
