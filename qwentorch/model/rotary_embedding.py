"""Rotary position embeddings (partial rotation, interleaved multimodal sections)."""

import torch
from torch import Tensor, nn

from qwentorch.types.model_config import Qwen4TextConfigType


class RotaryEmbedding(nn.Module):
    """Turns (time, height, width) positions into the cosines and sines that rotate attention queries and keys.

    Each rotary frequency reads one of the three position axes, interleaved T, H, W, T, H, W, ...
    A text token has the same position on all three, which makes this ordinary 1D rotary embedding.
    """

    inv_freq: Tensor
    axis_of_frequency: Tensor

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        rotary_dim = int(config.head_dim * config.rope_parameters.partial_rotary_factor)
        _, height_frequencies, width_frequencies = config.rope_parameters.mrope_section
        axis_of_frequency = torch.zeros(rotary_dim // 2, dtype=torch.long)
        axis_of_frequency[1 : height_frequencies * 3 : 3] = 1
        axis_of_frequency[2 : width_frequencies * 3 : 3] = 2

        inv_freq = 1.0 / (config.rope_parameters.rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("axis_of_frequency", axis_of_frequency, persistent=False)

    def forward(self, position_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Computes the rotation for every position.

        Args:
            position_ids: (3, batch, sequence) positions along time, height, width.

        Returns:
            Cosines and sines, each (batch, sequence, rotary_dim).
        """
        angles = position_ids[..., None].float() * self.inv_freq
        angles = torch.gather(angles, 0, self.axis_of_frequency.expand(1, *angles.shape[1:])).squeeze(0)
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()


def apply_rotary_embedding(states: Tensor, cos: Tensor, sin: Tensor, heads_axis: int) -> Tensor:
    """Rotates the leading `rotary_dim` dimensions of every head; the remaining dimensions carry no position.

    Args:
        states: Per-head vectors, (batch, sequence, head_dim) with a heads axis inserted at `heads_axis`.
        cos: (batch, sequence, rotary_dim) from `RotaryEmbedding`.
        sin: Same shape as `cos`.
        heads_axis: Where the heads axis sits in `states`.
    """
    cos, sin = cos.unsqueeze(heads_axis).to(states.dtype), sin.unsqueeze(heads_axis).to(states.dtype)
    rotary_dim = cos.shape[-1]
    rotated, unrotated = states[..., :rotary_dim], states[..., rotary_dim:]
    first_half, second_half = rotated.chunk(2, dim=-1)
    rotated = rotated * cos + torch.cat((-second_half, first_half), dim=-1) * sin
    return torch.cat((rotated, unrotated), dim=-1)
