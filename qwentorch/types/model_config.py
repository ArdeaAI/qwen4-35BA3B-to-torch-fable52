"""Model configuration types (text and vision), loadable from the official `config.json`.

Field names are the official keys, so a config file and these types read side by side.
"""

import json
import math
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal, Self

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

type SequenceMixerType = Literal["linear_attention", "full_attention"]
# error: how wrong the readout was about the token that arrived. label: that token alone, the control that carries no prediction.
type SurpriseSignalType = Literal["error", "label"]

# Official keys that do not shape the model, each with why it is safe to drop.
_IGNORED_KEYS = frozenset(
    {
        "architectures",  # transformers plumbing
        "model_type",
        "transformers_version",
        "language_model_only",
        "tie_word_embeddings",  # restates text_config.tie_word_embeddings
    }
)
_IGNORED_TEXT_KEYS = frozenset(
    {
        "model_type",  # transformers plumbing
        "dtype",
        "use_cache",
        "output_router_logits",
        "full_attention_interval",  # restates layer_types
        "partial_rotary_factor",  # restates rope_parameters.partial_rotary_factor
        "mamba_ssm_dtype",  # not read by the reference
        "split_ngram_parts",  # checkpoint storage: how many shards each n-gram table is saved in
    }
)
_IGNORED_VISION_KEYS = frozenset(
    {
        "model_type",  # transformers plumbing
        "deepstack_visual_indexes",  # not read by the reference
    }
)


def _build[ConfigT: DataclassInstance](config_type: type[ConfigT], raw: dict[str, Any], ignored_keys: frozenset[str] = frozenset(), **converted: Any) -> ConfigT:
    """Builds a config from parsed JSON, with `converted` replacing values that need more than a copy.

    Raises:
        ValueError: A key is neither a field nor explicitly ignored, so no official setting is dropped silently.
    """
    field_names = {field.name for field in fields(config_type)}
    unmodeled_keys = raw.keys() - field_names - ignored_keys
    if unmodeled_keys:
        raise ValueError(f"{config_type.__name__} does not model {sorted(unmodeled_keys)}")
    return config_type(**{key: value for key, value in raw.items() if key in field_names} | converted)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True, kw_only=True)
class RotaryParametersType:
    rope_type: str
    rope_theta: float
    partial_rotary_factor: float  # share of each attention head's dimensions that get rotated
    mrope_section: tuple[int, int, int]  # rotary frequencies given to (time, height, width) positions
    mrope_interleaved: bool


@dataclass(frozen=True, kw_only=True)
class MultiTokenPredictionConfigType:
    num_hidden_layers: int
    layer_types: tuple[SequenceMixerType, ...]
    rope_theta: float
    hybrid: bool
    mtp_use_hidden_state_from_layer: int | None


@dataclass(frozen=True, kw_only=True)
class SurpriseFeedbackConfigType:
    """This repo's research addition, see `SurpriseFeedback`. The official model has none."""

    layer_id: int  # one-indexed, like `ple_layer_ids`: the readout predicts from the streams entering this layer, and the feedback is added to them
    signal: SurpriseSignalType


@dataclass(frozen=True, kw_only=True)
class Qwen4TextConfigType:
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    layer_types: tuple[SequenceMixerType, ...]
    max_position_embeddings: int
    hidden_act: str
    rms_norm_eps: float
    initializer_range: float
    tie_word_embeddings: bool
    bos_token_id: int
    eos_token_id: int
    pad_token_id: int | None

    # Sparse attention, the mixer of "full_attention" layers.
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    attention_bias: bool
    attention_dropout: float
    rope_parameters: RotaryParametersType

    # Indexer: scores past tokens in blocks of `indexer_compress_ratio` and lets each query attend to `indexer_budget` of them.
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int

    # Gated DeltaNet, the mixer of "linear_attention" layers.
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str

    # Mixture of experts.
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    router_aux_loss_coef: float
    norm_topk_prob: bool = True  # absent from the official config; the reference's default

    # Hyper-connections ("hc"): the residual is `hc_count` parallel streams, mixed through a rank-`hc_lowrank` bottleneck.
    hc_count: int
    hc_lowrank: int

    # Per-layer embedding ("ple"): hashed n-gram embeddings added at the one-indexed layers in `ple_layer_ids`.
    ple_layer_ids: tuple[int, ...]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    seed: int = 1234  # absent from the official config; the reference's default

    # Multi-token prediction ("mtp").
    mtp: MultiTokenPredictionConfigType
    mtp_num_hidden_layers: int
    mtp_use_dedicated_embeddings: bool

    # Surprise feedback: absent from the official config, and off unless a config asks for it.
    surprise_feedback: SurpriseFeedbackConfigType | None = None

    def __post_init__(self) -> None:
        rotary_dim = int(self.head_dim * self.rope_parameters.partial_rotary_factor)
        ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram

        _require(len(self.layer_types) == self.num_hidden_layers, "layer_types needs one entry per hidden layer")
        _require(set(self.layer_types) <= {"linear_attention", "full_attention"}, f"unsupported layer types in {self.layer_types}")
        _require(not self.tie_word_embeddings, "the output head has its own weights, untied from the token embedding")
        _require(self.num_attention_heads % self.num_key_value_heads == 0, "num_attention_heads must be a multiple of num_key_value_heads")
        _require(self.rope_parameters.rope_type == "default", f"unsupported rope_type {self.rope_parameters.rope_type!r}")
        _require(2 * sum(self.rope_parameters.mrope_section) == rotary_dim, f"mrope_section must sum to half the rotary dimension ({rotary_dim})")
        _require(self.indexer_kv_heads == 1, "the indexer shares one key head")
        _require(self.indexer_budget % self.indexer_compress_ratio == 0, "indexer_budget must be a multiple of indexer_compress_ratio")
        _require(rotary_dim <= self.indexer_head_dim, f"the rotary dimension ({rotary_dim}) must fit in indexer_head_dim")
        _require(self.linear_num_value_heads % self.linear_num_key_heads == 0, "linear_num_value_heads must be a multiple of linear_num_key_heads")
        _require(self.output_gate_type in {"sigmoid", "silu"}, f"unsupported output_gate_type {self.output_gate_type!r}")
        _require(0 < self.num_experts_per_tok <= self.num_experts, "num_experts_per_tok must be in [1, num_experts]")
        _require(self.hc_count > 1, "hyper-connections need more than one residual stream")
        _require(self.ple_embed_dim % ngram_heads == 0, f"ple_embed_dim must split evenly across {ngram_heads} n-gram heads")
        _require(
            all(1 <= layer_id <= self.num_hidden_layers and self.layer_types[layer_id - 1] == "linear_attention" for layer_id in self.ple_layer_ids),
            "ple_layer_ids must be one-indexed linear_attention layers",
        )
        _require(len(self.mtp.layer_types) == self.mtp.num_hidden_layers == self.mtp_num_hidden_layers, "mtp.layer_types needs one entry per multi-token prediction layer")
        _require(not self.mtp_use_dedicated_embeddings, "the multi-token prediction head reads the body's token embeddings")
        _require(self.mtp.mtp_use_hidden_state_from_layer is None, "the multi-token prediction head continues from the body's last layer")
        if self.surprise_feedback is not None:
            _require(self.surprise_feedback.signal in {"error", "label"}, f"unsupported surprise signal {self.surprise_feedback.signal!r}")
            # Layer 1 has no layer below it to make a prediction.
            _require(2 <= self.surprise_feedback.layer_id <= self.num_hidden_layers, "surprise_feedback.layer_id must be a one-indexed layer after the first")

    def for_multi_token_prediction(self) -> Self:
        """The config of the multi-token prediction head's own layers, which carry no n-gram embedding and no surprise feedback."""
        rope_parameters = replace(self.rope_parameters, rope_theta=self.mtp.rope_theta)
        head_layers = replace(self, num_hidden_layers=self.mtp.num_hidden_layers, layer_types=self.mtp.layer_types, ple_layer_ids=(), surprise_feedback=None)
        return replace(head_layers, rope_parameters=rope_parameters)


@dataclass(frozen=True, kw_only=True)
class Qwen4VisionConfigType:
    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    hidden_act: str
    in_channels: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    num_position_embeddings: int
    out_hidden_size: int
    initializer_range: float

    def __post_init__(self) -> None:
        _require(self.hidden_size % (4 * self.num_heads) == 0, "each attention head must split into rotation pairs for rows and for columns")
        _require(math.isqrt(self.num_position_embeddings) ** 2 == self.num_position_embeddings, "learned positions must form a square grid")


@dataclass(frozen=True, kw_only=True)
class Qwen4ConfigType:
    text_config: Qwen4TextConfigType
    vision_config: Qwen4VisionConfigType
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int

    def __post_init__(self) -> None:
        _require(self.vision_config.out_hidden_size == self.text_config.hidden_size, "the vision tower must project into the text hidden size")

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Parses a config file's text, official or ours.

        Raises:
            ValueError: A key is not modeled, or the architecture is inconsistent.
        """
        raw = json.loads(text)
        raw_text, raw_rotary, raw_mtp = raw["text_config"], raw["text_config"]["rope_parameters"], raw["text_config"]["mtp"]
        raw_surprise = raw_text.get("surprise_feedback")
        text_config = _build(
            Qwen4TextConfigType,
            raw_text,
            _IGNORED_TEXT_KEYS,
            layer_types=tuple(raw_text["layer_types"]),
            ple_layer_ids=tuple(raw_text["ple_layer_ids"]),
            rope_parameters=_build(RotaryParametersType, raw_rotary, mrope_section=tuple(raw_rotary["mrope_section"])),
            mtp=_build(MultiTokenPredictionConfigType, raw_mtp, layer_types=tuple(raw_mtp["layer_types"])),
            surprise_feedback=_build(SurpriseFeedbackConfigType, raw_surprise) if raw_surprise is not None else None,
        )
        vision_config = _build(Qwen4VisionConfigType, raw["vision_config"], _IGNORED_VISION_KEYS)
        return _build(cls, raw, _IGNORED_KEYS, text_config=text_config, vision_config=vision_config)
