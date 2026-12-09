"""One decoder layer: gated residual, sequence mixer, gated residual, mixture of experts."""

from torch import Tensor, nn

from qwentorch.model.decoding_cache import LayerStateType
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

    def initial_state(self, batch_size: int) -> LayerStateType:
        """The state before any token, for the modules of this layer that keep one."""
        return LayerStateType(
            ngram_embedding=self.ple.initial_state(batch_size) if self.ple is not None else None,
            delta_net=self.linear_attn.initial_state(batch_size) if self.layer_type == "linear_attention" else None,
            attention=self.self_attn.initial_state(batch_size) if self.layer_type != "linear_attention" else None,
        )

    def forward(
        self,
        streams: Tensor,
        cos: Tensor,
        sin: Tensor,
        token_ids: Tensor | None = None,
        state: LayerStateType | None = None,
        reused_indexer_trace: IndexerTraceType | None = None,
    ) -> tuple[Tensor, Tensor, IndexerTraceType | None]:
        """Runs the layer.

        Args:
            streams: (batch, sequence, hc_count * hidden_size): the tokens that follow those `state` has seen.
            cos: (batch, sequence, rotary_dim) from `RotaryEmbedding`.
            sin: Same shape as `cos`.
            token_ids: (batch, sequence), for the n-gram embedding of a layer that has one.
            state: Updated in place. Omitted, the tokens start a sequence.
            reused_indexer_trace: For a sparse-attention layer, see `SparseAttention.forward`.

        Returns:
            The updated streams, the router logits (batch * sequence, num_experts), and a sparse-attention layer's indexer trace.

        Raises:
            ValueError: The layer has an n-gram embedding and no `token_ids` to hash.
        """
        state = state or LayerStateType()
        if self.ple is not None:
            if token_ids is None:
                raise ValueError("a layer with an n-gram embedding needs token_ids")
            streams = streams + self.ple(streams, token_ids, state.ngram_embedding)

        block_input, injection_gates = self.attn_hyper_connection(streams)
        if self.layer_type == "linear_attention":
            mixed, indexer_trace = self.linear_attn(block_input, state.delta_net), None
        else:
            mixed, indexer_trace = self.self_attn(block_input, cos, sin, state.attention, reused_indexer_trace)
        streams = inject(streams, mixed, injection_gates)

        block_input, injection_gates = self.mlp_hyper_connection(streams)
        expert_output, router_logits = self.mlp(block_input)
        return inject(streams, expert_output, injection_gates), router_logits, indexer_trace
