"""Language model body: token embedding, decoder layers, final stream mixer."""

import torch
from torch import Tensor, nn

from qwentorch.model.decoder_layer import DecoderLayer
from qwentorch.model.decoding_cache import LayerStateType
from qwentorch.model.gated_residual import StreamMixer
from qwentorch.model.rotary_embedding import RotaryEmbedding
from qwentorch.model.surprise_feedback import SurpriseFeedback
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
        self.surprise_feedback = SurpriseFeedback(config, config.surprise_feedback) if config.surprise_feedback is not None else None

    def initial_state(self, batch_size: int) -> list[LayerStateType]:
        """Every layer's state before any token."""
        # The check is for the type checker: a `ModuleList` forgets what it holds.
        states = [layer.initial_state(batch_size) for layer in self.layers if isinstance(layer, DecoderLayer)]
        if self.surprise_feedback is not None:
            states[self.surprise_feedback.layer_index].surprise_feedback = self.surprise_feedback.initial_state(batch_size)
        return states

    def forward(
        self, embeddings: Tensor, position_ids: Tensor, token_ids: Tensor, layer_states: list[LayerStateType] | None = None, output_embedding: Tensor | None = None
    ) -> tuple[Tensor, Tensor, list[IndexerTraceType], Tensor, Tensor | None]:
        """Runs the decoder stack.

        Args:
            embeddings: (batch, sequence, hidden_size), from `embed_tokens` or the vision tower: the tokens that follow those `layer_states` have seen.
            position_ids: (3, batch, sequence) positions along time, height, width.
            token_ids: (batch, sequence), hashed by the n-gram embeddings.
            layer_states: Updated in place. Omitted, the tokens start a sequence.
            output_embedding: (vocab_size, hidden_size): the output head's weight, which a model with surprise feedback predicts through.

        Returns:
            Hidden states (batch, sequence, hidden_size), every layer's router logits (layers, batch * sequence, num_experts),
            the indexer trace of each sparse-attention layer, and the residual streams (batch, sequence, hc_count * hidden_size)
            the hidden states were mixed from. Then the readout logits of a model with surprise feedback, see `SurpriseFeedback.forward`.

        Raises:
            ValueError: The model has surprise feedback and no `output_embedding` to predict through.
        """
        cos, sin = self.rotary_emb(position_ids)
        # Every residual stream starts as a copy of the embedding.
        streams = embeddings.repeat(1, 1, self.stream_count)
        router_logits, indexer_traces, readout_logits = [], [], None
        for layer_index, layer in enumerate(self.layers):
            layer_state = layer_states[layer_index] if layer_states else None
            if self.surprise_feedback is not None and layer_index == self.surprise_feedback.layer_index:
                if output_embedding is None:
                    raise ValueError("a model with surprise feedback needs the output_embedding")
                feedback, readout_logits = self.surprise_feedback(streams, token_ids, output_embedding, layer_state.surprise_feedback if layer_state else None)
                streams = streams + feedback
            streams, layer_router_logits, indexer_trace = layer(streams, cos, sin, token_ids, layer_state)
            router_logits.append(layer_router_logits)
            if indexer_trace is not None:
                indexer_traces.append(indexer_trace)
        return self.hyper_connection_mixer(streams), torch.stack(router_logits), indexer_traces, streams, readout_logits
