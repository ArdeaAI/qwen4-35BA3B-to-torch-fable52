"""Language model body: token embedding, decoder layers, final stream mixer."""

import torch
from torch import Tensor, nn

from qwentorch.model.decoder_layer import DecoderLayer
from qwentorch.model.decoding_cache import LayerStateType
from qwentorch.model.gated_residual import StreamMixer
from qwentorch.model.rotary_embedding import RotaryEmbedding
from qwentorch.types.indexer_trace import IndexerTraceType
from qwentorch.types.model_config import Qwen4TextConfigType


class TextModel(nn.Module):
    """One embedding per token in, one hidden state per token out. The caller embeds, since image tokens take their embedding from the vision tower."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.stream_count = config.hc_count
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(DecoderLayer(config, layer_index) for layer_index in range(config.num_hidden_layers))
        self.rotary_emb = RotaryEmbedding(config)
        self.hyper_connection_mixer = StreamMixer(config)

    def initial_state(self, batch_size: int) -> list[LayerStateType]:
        """Every layer's state before any token."""
        # The check is for the type checker: a `ModuleList` forgets what it holds.
        return [layer.initial_state(batch_size) for layer in self.layers if isinstance(layer, DecoderLayer)]

    def forward(
        self, embeddings: Tensor, position_ids: Tensor, token_ids: Tensor, layer_states: list[LayerStateType] | None = None
    ) -> tuple[Tensor, Tensor, list[IndexerTraceType], Tensor]:
        """Runs the decoder stack.

        Args:
            embeddings: (batch, sequence, hidden_size), from `embed_tokens` or the vision tower: the tokens that follow those `layer_states` have seen.
            position_ids: (3, batch, sequence) positions along time, height, width.
            token_ids: (batch, sequence), hashed by the n-gram embeddings.
            layer_states: Updated in place. Omitted, the tokens start a sequence.

        Returns:
            Hidden states (batch, sequence, hidden_size), every layer's router logits (layers, batch * sequence, num_experts),
            the indexer trace of each sparse-attention layer, and the residual streams (batch, sequence, hc_count * hidden_size)
            the hidden states were mixed from.
        """
        cos, sin = self.rotary_emb(position_ids)
        # Every residual stream starts as a copy of the embedding.
        streams = embeddings.repeat(1, 1, self.stream_count)
        router_logits, indexer_traces = [], []
        for layer_index, layer in enumerate(self.layers):
            streams, layer_router_logits, indexer_trace = layer(streams, cos, sin, token_ids, layer_states[layer_index] if layer_states else None)
            router_logits.append(layer_router_logits)
            if indexer_trace is not None:
                indexer_traces.append(indexer_trace)
        return self.hyper_connection_mixer(streams), torch.stack(router_logits), indexer_traces, streams
