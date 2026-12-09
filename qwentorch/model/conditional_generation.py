"""Top-level model: multimodal body, language-model head, multi-token prediction head."""

from collections.abc import Sequence
from functools import partial

import torch
from torch import Tensor, nn

from qwentorch.model.decoding_cache import DecodingCacheType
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
    """The whole model, laid out like the checkpoint: the body under `model`, then the head that turns hidden states into token logits."""

    def __init__(self, config: Qwen4ConfigType) -> None:
        super().__init__()
        self.model = MultimodalModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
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
        hidden_states, router_logits, indexer_traces = self.model(token_ids, images, cache)
        return self.lm_head(hidden_states), router_logits, indexer_traces
