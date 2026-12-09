"""Gated residual (hyper-connections): mixes the 4 residual streams into a block input and gates the block output back into each stream.

The streams travel side by side in the last axis: (batch, sequence, hc_count * hidden_size).
"""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.rms_norm import RmsNorm
from qwentorch.types.model_config import Qwen4TextConfigType


class _StreamReader(nn.Module):
    """What the two classes below share: normalize each stream, then blend the streams into one hidden state."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.stream_count = config.hc_count
        streams_size = config.hc_count * config.hidden_size
        self.hc_norm = RmsNorm(streams_size, eps=config.rms_norm_eps, group_size=config.hidden_size)
        self.input_mix_weight_down = nn.Linear(streams_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, streams_size, bias=False)

    def _blend(self, normed_streams: Tensor) -> Tensor:
        # A low-rank bottleneck sees all streams at once and gates every dimension of every stream.
        gates = torch.sigmoid(self.input_mix_weight_up(F.silu(self.input_mix_weight_down(normed_streams) / self.stream_count)))
        return (gates * normed_streams).unflatten(-1, (self.stream_count, -1)).mean(dim=-2)


class StreamMixer(_StreamReader):
    """Collapses the residual streams into the model's final hidden state."""

    def forward(self, streams: Tensor) -> Tensor:
        return self._blend(self.hc_norm(streams))


class GatedResidual(_StreamReader):
    """The residual connection around one block (a sequence mixer or the experts).

    Call it for the block's input, run the block, then `inject` the block's output back into the streams.
    """

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__(config)
        self.block_inject_weight = nn.Linear(config.hc_count * config.hidden_size, config.hc_count, bias=False)

    def forward(self, streams: Tensor) -> tuple[Tensor, Tensor]:
        """Reads the block's input out of the streams.

        Returns:
            The block input (batch, sequence, hidden_size), and one gate per stream (batch, sequence, hc_count) for `inject`.
        """
        normed_streams = self.hc_norm(streams)
        # In (0, 2), centered on 1: a plain residual connection would be a constant 1 for every stream.
        injection_gates = 2 * torch.sigmoid(self.block_inject_weight(normed_streams) / self.stream_count)
        return self._blend(normed_streams), injection_gates


def inject(streams: Tensor, block_output: Tensor, injection_gates: Tensor) -> Tensor:
    """Adds the block's output to every residual stream, scaled by that stream's gate."""
    return streams + (injection_gates.unsqueeze(-1) * block_output.unsqueeze(-2)).flatten(-2)
