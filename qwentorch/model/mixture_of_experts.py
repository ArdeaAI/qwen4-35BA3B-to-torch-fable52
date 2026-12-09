"""Mixture of experts: top-k router, routed experts, and an always-on shared expert."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.activations import ACTIVATIONS
from qwentorch.types.model_config import Qwen4TextConfigType


class GatedFeedForward(nn.Module):
    """Feed-forward layer whose hidden units are an activated projection times a linear one (SwiGLU when the activation is SiLU)."""

    def __init__(self, hidden_size: int, intermediate_size: int, activation: str) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.activation = ACTIVATIONS[activation]

    def forward(self, states: Tensor) -> Tensor:
        return self.down_proj(self.activation(self.gate_proj(states)) * self.up_proj(states))


class ExpertRouter(nn.Module):
    """Scores every expert for each token and keeps the best few."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.normalizes_top_k = config.norm_topk_prob
        self.weight = nn.Parameter(torch.empty(config.num_experts, config.hidden_size).normal_(std=config.initializer_range))

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Routes each token.

        Args:
            states: (tokens, hidden_size).

        Returns:
            Router logits (tokens, num_experts), then the weights and indices of the selected experts, each (tokens, top_k).
        """
        logits = F.linear(states, self.weight)
        weights, selected_experts = torch.topk(F.softmax(logits, dim=-1, dtype=torch.float), self.top_k, dim=-1)
        if self.normalizes_top_k:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(logits.dtype), selected_experts


class Experts(nn.Module):
    """The routed experts: one gated feed-forward layer each, their weights stacked along a leading experts axis."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        experts, intermediate, hidden = config.num_experts, config.moe_intermediate_size, config.hidden_size
        # Gate and up projections share one matrix: its output splits in half.
        self.gate_up_proj = nn.Parameter(torch.empty(experts, 2 * intermediate, hidden).normal_(std=config.initializer_range))
        self.down_proj = nn.Parameter(torch.empty(experts, hidden, intermediate).normal_(std=config.initializer_range))
        self.activation = ACTIVATIONS[config.hidden_act]

    def forward(self, states: Tensor, selected_experts: Tensor, routing_weights: Tensor) -> Tensor:
        output = torch.zeros_like(states)
        # This is where the sparsity pays: an expert runs only on the tokens routed to it.
        for expert_index in selected_experts.unique():
            token_index, slot_index = torch.where(selected_experts == expert_index)
            gate, up = F.linear(states[token_index], self.gate_up_proj[expert_index]).chunk(2, dim=-1)
            expert_output = F.linear(self.activation(gate) * up, self.down_proj[expert_index])
            output.index_add_(0, token_index, expert_output * routing_weights[token_index, slot_index, None])
        return output


class MixtureOfExperts(nn.Module):
    """A layer's feed-forward stage: each token's routed experts, plus a shared expert every token passes through."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.gate = ExpertRouter(config)
        self.experts = Experts(config)
        self.shared_expert = GatedFeedForward(config.hidden_size, config.shared_expert_intermediate_size, config.hidden_act)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def forward(self, states: Tensor) -> tuple[Tensor, Tensor]:
        """Runs the experts.

        Returns:
            The output, shaped like `states`, and the router logits (tokens, num_experts) for the load-balancing loss.
        """
        tokens = states.flatten(0, -2)
        router_logits, routing_weights, selected_experts = self.gate(tokens)
        routed = self.experts(tokens, selected_experts, routing_weights)
        shared = torch.sigmoid(self.shared_expert_gate(tokens)) * self.shared_expert(tokens)
        return (routed + shared).view_as(states), router_logits
