"""RMS normalization, including the grouped form that normalizes each residual stream separately."""

import torch
from torch import Tensor, nn

from qwentorch.model.activations import ACTIVATIONS


class RmsNorm(nn.Module):
    """Rescales the input to unit root-mean-square, then applies a learned gain per dimension.

    The gain is stored as its offset from 1, so zero-initialized weights leave the normalized input unchanged.
    With `group_size`, each run of that many dimensions is normalized on its own.
    """

    def __init__(self, size: int, eps: float, group_size: int | None = None) -> None:
        super().__init__()
        self.eps = eps
        self.group_size = group_size or size
        self.weight = nn.Parameter(torch.zeros(size))

    def forward(self, states: Tensor) -> Tensor:
        # Computed in float32 and cast back, as the reference does: mean-of-squares is too lossy in half precision.
        groups = states.float().unflatten(-1, (-1, self.group_size))
        normed = (groups * torch.rsqrt(groups.pow(2).mean(-1, keepdim=True) + self.eps)).flatten(-2)
        return (normed * (1.0 + self.weight.float())).type_as(states)


class GatedRmsNorm(nn.Module):
    """RMS normalization followed by an elementwise gate: the output stage of Gated DeltaNet.

    Unlike `RmsNorm`, the gain is stored directly, so it initializes to ones.
    """

    def __init__(self, size: int, eps: float, activation: str) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))
        self.activation = ACTIVATIONS[activation]

    def forward(self, states: Tensor, gate: Tensor) -> Tensor:
        normed = states.float() * torch.rsqrt(states.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * normed.type_as(states) * self.activation(gate.float())).type_as(states)
