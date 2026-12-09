"""Causal depthwise convolution: each channel's weighted sum over its own most recent inputs."""

import torch
from torch import Tensor, nn


class CausalConvolution(nn.Module):
    """Gives every channel a little local context: a learned weighted sum of its last few inputs, never a later one.

    The weight is the one `nn.Conv1d(channels, channels, kernel_size, groups=channels)` would hold. The sum is written out
    because that grouped convolution takes tens of milliseconds on a CPU however short its input, and this is a few multiply-adds.
    """

    def __init__(self, channels: int, kernel_size: int, dilation: int, std: float) -> None:
        """
        Args:
            channels: How many channels, each convolved on its own.
            kernel_size: How many inputs a sum takes.
            dilation: How many places apart those inputs are.
            std: The spread of the initial weights.
        """
        super().__init__()
        self.dilation = dilation
        self.reach = (kernel_size - 1) * dilation
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size).normal_(std=std))

    def initial_window(self, batch_size: int) -> Tensor:
        """Zeros, standing in for the inputs before the start of a sequence."""
        return self.weight.new_zeros(batch_size, self.weight.shape[0], self.reach)

    def forward(self, inputs: Tensor, window: Tensor) -> tuple[Tensor, Tensor]:
        """Convolves the inputs that follow those already seen.

        Args:
            inputs: (batch, channels, sequence).
            window: (batch, channels, reach): the inputs just before these.

        Returns:
            The outputs, shaped like `inputs`, and the window for the inputs that come next.
        """
        sequence = inputs.shape[-1]
        padded = torch.cat((window, inputs), dim=-1)
        # The last tap weighs each input itself, the tap before it the input `dilation` places back, and so on.
        taps = [self.weight[:, 0, tap, None] * padded[..., tap * self.dilation : tap * self.dilation + sequence] for tap in range(self.weight.shape[-1])]
        return torch.stack(taps).sum(0), padded[..., sequence:]
