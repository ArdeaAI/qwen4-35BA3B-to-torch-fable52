"""Multi-token prediction head: one extra decoder layer that drafts tokens beyond the next one."""

import torch.nn.functional as F
from torch import Tensor, nn

from qwentorch.model.decoder_layer import DecoderLayer
from qwentorch.model.gated_residual import StreamMixer
from qwentorch.model.rms_norm import RmsNorm
from qwentorch.model.rotary_embedding import RotaryEmbedding
from qwentorch.types.indexer_trace import IndexerTraceType
from qwentorch.types.model_config import Qwen4TextConfigType


class MultiTokenPredictionHead(nn.Module):
    """Drafts the tokens after the next one, without another pass through the body.

    At a position, the body has read the sequence so far and scores the next token. Told which token that was, the head
    scores the one after it: a decoder layer over the body's residual streams, each with that token's embedding added in.
    Its own streams, with the token after that, feed it again for a third token, and so on.

    The reference drops these weights on load. The forward pass follows SGLang's `qwen4_exp_mtp.py`, which serves them for
    speculative decoding: the head drafts and the body checks every draft in one pass.
    """

    def __init__(self, config: Qwen4TextConfigType) -> None:
        super().__init__()
        self.stream_count = config.hc_count
        layers_config = config.for_multi_token_prediction()
        self.pre_fc_norm_embedding = RmsNorm(config.hidden_size, config.rms_norm_eps)
        # One scale for the streams together, where a gated residual's norm scales each on its own.
        self.pre_fc_norm_hidden = RmsNorm(config.hc_count * config.hidden_size, config.rms_norm_eps)
        self.fc_embedding = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.layers = nn.ModuleList(DecoderLayer(layers_config, layer_index) for layer_index in range(layers_config.num_hidden_layers))
        self.rotary_emb = RotaryEmbedding(layers_config)
        self.hyper_connection_mixer = StreamMixer(config)

    def forward(self, streams: Tensor, embeddings: Tensor, position_ids: Tensor, step_count: int) -> tuple[list[Tensor], list[Tensor], list[IndexerTraceType]]:
        """Drafts `step_count` tokens past the next one, at every position of whole sequences at once.

        Args:
            streams: (batch, sequence, hc_count * hidden_size): the body's residual streams, before its mixer.
            embeddings: (batch, sequence, hidden_size): what the body read to get there.
            position_ids: (3, batch, sequence) positions along time, height, width.
            step_count: May be 0.

        Returns:
            Per step, hidden states (batch, sequence, hidden_size) for the body's output head: step k's at a position score the token k + 1 places on.
            Per step and layer, the router logits (batch * sequence, num_experts).
            And the indexer trace of each sparse-attention layer, from the first step.
        """
        cos, sin = self.rotary_emb(position_ids)
        hidden_states, router_logits = [], []
        first_step_traces: list[IndexerTraceType | None] = []
        for step in range(1, step_count + 1):
            # Step k reads the token k places on. The last k positions have none left: they read zeros, and their drafts stand for nothing.
            read = self.fc_embedding(self.pre_fc_norm_embedding(F.pad(embeddings[:, step:], (0, 0, 0, step))))
            streams = (read.unsqueeze(-2) + self.fc_hidden(self.pre_fc_norm_hidden(streams).unflatten(-1, (self.stream_count, -1)))).flatten(-2)
            for layer_index, layer in enumerate(self.layers):
                # Later steps attend where the first step's indexer pointed, so it runs once however many tokens are drafted.
                streams, layer_router_logits, indexer_trace = layer(streams, cos, sin, reused_indexer_trace=first_step_traces[layer_index] if step > 1 else None)
                router_logits.append(layer_router_logits)
                if step == 1:
                    first_step_traces.append(indexer_trace)
            hidden_states.append(self.hyper_connection_mixer(streams))
        return hidden_states, router_logits, [trace for trace in first_step_traces if trace is not None]
