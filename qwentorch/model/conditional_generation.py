"""Top-level model: multimodal body, language-model head, multi-token prediction head."""

from collections.abc import Sequence
from functools import partial

import torch
from torch import Tensor, nn

from qwentorch.model.decoding_cache import DecodingCacheType
from qwentorch.model.multi_token_prediction import MultiTokenPredictionHead
from qwentorch.model.multimodal_model import MultimodalModel
from qwentorch.types.indexer_trace import IndexerTraceType
from qwentorch.types.model_config import Qwen4ConfigType


def _initialize_weights(module: nn.Module, std: float) -> None:
    """The reference's scheme for stock layers. Our own modules initialize their parameters where they create them."""
    if isinstance(module, (nn.Linear, nn.Conv3d, nn.Embedding)):
        nn.init.normal_(module.weight, std=std)
    if isinstance(module, (nn.Linear, nn.Conv3d)) and module.bias is not None:
        nn.init.zeros_(module.bias)
    if isinstance(module, nn.Embedding) and module.padding_idx is not None:
        with torch.no_grad():
            module.weight[module.padding_idx].zero_()


class ConditionalGenerationModel(nn.Module):
    """The whole model, laid out like the checkpoint: the body under `model`, the head that turns hidden states into token logits, and the head that drafts further tokens."""

    def __init__(self, config: Qwen4ConfigType) -> None:
        super().__init__()
        self.model = MultimodalModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.mtp = MultiTokenPredictionHead(config.text_config)
        self.apply(partial(_initialize_weights, std=config.text_config.initializer_range))
        # The vision tower has its own spread, so it is drawn again.
        self.model.visual.apply(partial(_initialize_weights, std=config.vision_config.initializer_range))

    def initial_cache(self, batch_size: int) -> DecodingCacheType:
        """What generation carries from step to step, before any token."""
        return self.model.initial_cache(batch_size)

    def forward(self, token_ids: Tensor, images: Sequence[Tensor] = (), cache: DecodingCacheType | None = None) -> tuple[Tensor, Tensor, list[IndexerTraceType]]:
        """Scores the next token at every position.

        Args:
            token_ids: (batch, sequence).
            images: The images that the sequence's image tokens stand for, see `MultimodalModel.forward`.
            cache: From `initial_cache`. Given, `token_ids` are only the tokens that follow those it has seen, and it is updated in place.

        Returns:
            Logits (batch, sequence, vocab_size), every layer's router logits (layers, batch * sequence, num_experts),
            and the indexer trace of each sparse-attention layer.
        """
        hidden_states, router_logits, indexer_traces, *_ = self.model(token_ids, images, cache, self.lm_head.weight)
        return self.lm_head(hidden_states), router_logits, indexer_traces

    def forward_with_drafts(self, token_ids: Tensor, images: Sequence[Tensor], draft_step_count: int) -> tuple[Tensor, Tensor, list[IndexerTraceType], list[Tensor]]:
        """`forward` over whole sequences, with the multi-token prediction head drafting the tokens after the next one.

        Args:
            token_ids: (batch, sequence).
            images: See `forward`.
            draft_step_count: How many tokens past the next one the head drafts at every position. May be 0.

        Returns:
            As `forward`, the head's router logits and indexer traces after the body's.
            Then per draft step, logits (batch, sequence, vocab_size): step k's at a position score the token k + 1 places on.
            Its last k positions had no token left to read, and score nothing.
        """
        logits, router_logits, indexer_traces, draft_logits, _ = self.forward_with_readout(token_ids, images, draft_step_count)
        return logits, router_logits, indexer_traces, draft_logits

    def forward_with_readout(
        self, token_ids: Tensor, images: Sequence[Tensor], draft_step_count: int
    ) -> tuple[Tensor, Tensor, list[IndexerTraceType], list[Tensor], Tensor | None]:
        """`forward_with_drafts`, and what trains the readout of a model with surprise feedback.

        Returns:
            As `forward_with_drafts`. Then the readout's logits (batch, sequence - 1, vocab_size): at a position, its score for the token that follows.
            None for a model without surprise feedback.
        """
        hidden_states, router_logits, indexer_traces, streams, readout_logits, embeddings, position_ids = self.model(token_ids, images, None, self.lm_head.weight)
        draft_hidden_states, draft_router_logits, draft_indexer_traces = self.mtp(streams, embeddings, position_ids, draft_step_count)
        draft_logits = [self.lm_head(step_hidden_states) for step_hidden_states in draft_hidden_states]
        logits = self.lm_head(hidden_states)
        return logits, torch.stack((*router_logits, *draft_router_logits)), indexer_traces + draft_indexer_traces, draft_logits, readout_logits
