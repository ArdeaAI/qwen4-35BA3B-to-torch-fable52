"""One decoder layer: gated residual, sequence mixer, gated residual, mixture of experts."""

from torch import Tensor, nn

from qwentorch.model.gated_delta_net import GatedDeltaNet
from qwentorch.model.gated_residual import GatedResidual, inject
from qwentorch.model.mixture_of_experts import MixtureOfExperts
from qwentorch.model.ngram_embedding import PerLayerEmbedding
from qwentorch.model.sparse_attention import SparseAttention
from qwentorch.types.indexer_trace import IndexerTraceType
from qwentorch.types.model_config import Qwen4TextConfigType


class DecoderLayer(nn.Module):
    """A sequence mixer, then the experts, each reading from and writing back to the residual streams."""

    def __init__(self, config: Qwen4TextConfigType, layer_index: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_index]
        # `ple_layer_ids` counts layers from one.
        self.ple = PerLayerEmbedding(config, config.ple_layer_ids.index(layer_index + 1)) if layer_index + 1 in config.ple_layer_ids else None
        self.attn_hyper_connection = GatedResidual(config)
        if self.layer_type == "linear_attention":
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = SparseAttention(config)
        self.mlp_hyper_connection = GatedResidual(config)
        self.mlp = MixtureOfExperts(config)

    def forward(self, streams: Tensor, cos: Tensor, sin: Tensor, token_ids: Tensor) -> tuple[Tensor, Tensor, IndexerTraceType | None]:
        """Runs the layer.

        Args:
            streams: (batch, sequence, hc_count * hidden_size).
            cos: (batch, sequence, rotary_dim) from `RotaryEmbedding`.
            sin: Same shape as `cos`.
            token_ids: (batch, sequence), for the n-gram embedding.

        Returns:
            The updated streams, the router logits (batch * sequence, num_experts), and a sparse-attention layer's indexer trace.
        """
        if self.ple is not None:
            streams = streams + self.ple(streams, token_ids)

        block_input, injection_gates = self.attn_hyper_connection(streams)
        mixed, indexer_trace = (self.linear_attn(block_input), None) if self.layer_type == "linear_attention" else self.self_attn(block_input, cos, sin)
        streams = inject(streams, mixed, injection_gates)

        block_input, injection_gates = self.mlp_hyper_connection(streams)
        expert_output, router_logits = self.mlp(block_input)
        return inject(streams, expert_output, injection_gates), router_logits, indexer_trace
