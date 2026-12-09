"""Language model body: token embedding, decoder layers, final stream mixer."""

import torch
from torch import Tensor, nn

from qwentorch.model.decoder_layer import DecoderLayer
from qwentorch.model.gated_residual import StreamMixer
from qwentorch.model.rotary_embedding import RotaryEmbedding
from qwentorch.types.model_config import Qwen4TextConfigType


class TextModel(nn.Module):
    """Token ids in, one hidden state per token out."""

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.stream_count = config.hc_count
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.layers = nn.ModuleList(DecoderLayer(config, layer_index) for layer_index in range(config.num_hidden_layers))
        self.rotary_emb = RotaryEmbedding(config)
        self.hyper_connection_mixer = StreamMixer(config)

    def forward(self, token_ids: Tensor) -> tuple[Tensor, Tensor]:
        """Runs the decoder stack.

        Args:
            token_ids: (batch, sequence).

        Returns:
            Hidden states (batch, sequence, hidden_size), and every layer's router logits (layers, batch * sequence, num_experts).
        """
        batch, sequence = token_ids.shape
        # Text sits at the same position on the time, height and width axes.
        cos, sin = self.rotary_emb(torch.arange(sequence, device=token_ids.device).expand(3, batch, -1))
        # Every residual stream starts as a copy of the token embedding.
        streams = self.embed_tokens(token_ids).repeat(1, 1, self.stream_count)
        router_logits = []
        for layer in self.layers:
            streams, layer_router_logits = layer(streams, cos, sin, token_ids)
            router_logits.append(layer_router_logits)
        return self.hyper_connection_mixer(streams), torch.stack(router_logits)
