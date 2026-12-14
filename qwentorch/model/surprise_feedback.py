"""Surprise feedback: tells the upper layers how wrong the lower layers were about each token. Opt-in, and no part of the official model.

A causal language model never sees its own predictions. At a position it reads the token that arrived, and nothing says whether
that token was expected. Here a readout predicts the next token from the residual streams partway up the stack. When the next
token arrives, the readout's error about it is added to the streams at that token's position, for every layer above to use.

The error is the gradient of the readout's log-likelihood of the token with respect to the readout's hidden state:

    innovation = output_embedding[token] - sum over the vocabulary of probability * output_embedding

It is zero when the token was predicted with certainty, and points from what was expected to what arrived otherwise.
A Gated DeltaNet layer above can store it under the context's key. Its memory then holds corrections to the lower layers'
predictions and spends no capacity on tokens they already predict, which is the hypothesis RESEARCH.md tests.

The readout sits below the layers it feeds, so a whole sequence is still computed in one parallel pass: position t + 1 at
the feedback layer needs only position t below that layer.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.decoding_cache import SurpriseFeedbackStateType
from qwentorch.model.rms_norm import RmsNorm
from qwentorch.types.model_config import Qwen4TextConfigType, SurpriseFeedbackConfigType


def _unit_rms(states: Tensor, eps: float) -> Tensor:
    return states * torch.rsqrt(states.pow(2).mean(-1, keepdim=True) + eps)


class SurpriseFeedback(nn.Module):
    """Reads a next-token prediction out of the streams, and feeds its error about the token that arrives back into them.

    Nothing here draws random numbers, and the injection starts at zero. A model with this module therefore starts with the
    same weights and computes the same function as the model without it, built from the same seed.
    """

    def __init__(self, config: Qwen4TextConfigType, feedback: SurpriseFeedbackConfigType) -> None:
        super().__init__()
        self.signal = feedback.signal
        self.layer_index = feedback.layer_id - 1
        self.hidden_size = config.hidden_size
        self.eps = config.rms_norm_eps
        # Withholds the feedback while the readout still runs: for measuring how much a trained model leans on it.
        self.is_silenced = False
        streams_size = config.hc_count * config.hidden_size
        self.readout_norm = RmsNorm(streams_size, config.rms_norm_eps, group_size=config.hidden_size)
        # Starts as the mean of the streams, read by the output head as the final hidden state is.
        self.readout_weight = nn.Parameter(torch.eye(config.hidden_size).repeat(1, config.hc_count) / config.hc_count)
        self.inject_weight = nn.Parameter(torch.zeros(streams_size, config.hidden_size))
        self.surprisal_weight = nn.Parameter(torch.zeros(streams_size))

    def readout_parameters(self) -> list[nn.Parameter]:
        """The parameters only the readout's own loss reaches. The injection's are left out: the model's loss trains those."""
        return [self.readout_norm.weight, self.readout_weight]

    def initial_state(self, batch_size: int) -> SurpriseFeedbackStateType:
        """The state before any token: no prediction waits to be checked."""
        return SurpriseFeedbackStateType(previous_readout=self.readout_weight.new_zeros(batch_size, 0, self.hidden_size))

    def forward(self, streams: Tensor, token_ids: Tensor, output_embedding: Tensor, state: SurpriseFeedbackStateType | None = None) -> tuple[Tensor, Tensor]:
        """Computes what to add to the streams.

        Args:
            streams: (batch, sequence, hc_count * hidden_size): the tokens that follow those `state` has seen.
            token_ids: (batch, sequence).
            output_embedding: (vocab_size, hidden_size): the output head's weight. A row is a token's direction in the hidden states the head reads.
            state: Updated in place. Omitted, the tokens start a sequence.

        Returns:
            The addition, shaped like `streams`: zero at a sequence's first token, which nothing predicted.
            Then the readout's logits (batch, scored, vocab_size) for every token here that a position before it predicted:
            all but the first of a sequence's start, so `scored` is `sequence - 1` there.
        """
        if state is None:
            state = self.initial_state(streams.shape[0])
        sequence = streams.shape[1]
        # Both detached: the readout watches the layers below and borrows the output head, and trains neither.
        output_embedding = output_embedding.detach()
        readout = F.linear(self.readout_norm(streams.detach()), self.readout_weight)
        pending = torch.cat((state.previous_readout.type_as(readout), readout), dim=1)
        state.previous_readout = pending[:, -1:].detach()
        # Every prediction but the newest now has its token: the one that arrived at the next position.
        scored = pending[:, :-1]
        arrived = token_ids[:, sequence - scored.shape[1] :]
        readout_logits = F.linear(scored, output_embedding)

        arrived_embedding = output_embedding[arrived].float()
        if self.signal == "error":
            scores = readout_logits.detach().float()
            log_probability = scores.gather(-1, arrived.unsqueeze(-1)) - scores.logsumexp(-1, keepdim=True)
            innovation = arrived_embedding - scores.softmax(-1) @ output_embedding.float()
            # The direction at unit scale, shrunk by the probability the token had: an expected token sends next to nothing.
            signal = _unit_rms(innovation, self.eps) * (1 - log_probability.exp())
            # In units of a uniform guess's surprisal, so it stays near [0, 1] whatever the vocabulary.
            surprisal = -log_probability / math.log(output_embedding.shape[0])
        else:
            signal = _unit_rms(arrived_embedding, self.eps)
            surprisal = signal.new_zeros(*signal.shape[:-1], 1)
        feedback = F.linear(signal.type_as(streams), self.inject_weight) + surprisal.type_as(streams) * self.surprisal_weight
        if self.is_silenced:
            feedback = torch.zeros_like(feedback)
        # A prediction is checked one position after it was made.
        return F.pad(feedback, (0, 0, sequence - scored.shape[1], 0)), readout_logits
