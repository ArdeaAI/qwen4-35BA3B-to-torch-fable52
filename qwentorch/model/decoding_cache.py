"""Incremental decoding state (attention keys/values, recurrent, convolution, indexer) carried between generation steps.

Run over a whole sequence, a module sees every earlier token at once. Fed a token at a time, it has to remember instead.
Each state here is what one module keeps of the tokens so far: enough to treat the next token exactly as if it had seen them all.
A module's `initial_state` is that memory before any token, and its `forward` updates the state it is given in place.
"""

from dataclasses import dataclass

from torch import Tensor


@dataclass
class PerLayerEmbeddingStateType:
    previous_token_ids: Tensor  # (batch, ngram_size - 1): the tokens an n-gram reaches back to
    convolution_window: Tensor  # (batch, hc_count * hidden_size, reach): the inputs the convolution still reaches back to


@dataclass
class GatedDeltaNetStateType:
    convolution_window: Tensor  # (batch, qkv_dim, kernel - 1): the inputs the convolution still reaches back to
    memory: Tensor  # (batch, value_heads, key_head_dim, value_head_dim): the delta rule's associative memory


@dataclass
class IndexerStateType:
    block_keys: Tensor  # (batch, finished blocks, indexer_head_dim): one key per finished block
    open_block_keys: Tensor  # (batch, less than a block, indexer_head_dim): token keys waiting for their block to fill
    open_block_cos: Tensor  # (batch, less than a block, rotary_dim): the rotations of those tokens' positions
    open_block_sin: Tensor


@dataclass
class SparseAttentionStateType:
    keys: Tensor  # (batch, tokens so far, key_value_heads, head_dim), rotated to their positions
    values: Tensor  # (batch, tokens so far, key_value_heads, head_dim)
    indexer: IndexerStateType


@dataclass
class SurpriseFeedbackStateType:
    previous_readout: Tensor  # (batch, 0 or 1, hidden_size): the last token's prediction, waiting for the token that proves it right or wrong


@dataclass
class LayerStateType:
    """One decoder layer's states. A layer has one kind of sequence mixer, and few have an n-gram embedding: the rest stay None."""

    ngram_embedding: PerLayerEmbeddingStateType | None = None
    delta_net: GatedDeltaNetStateType | None = None
    attention: SparseAttentionStateType | None = None
    surprise_feedback: SurpriseFeedbackStateType | None = None  # only at the layer whose input takes the feedback


@dataclass
class DecodingCacheType:
    layers: list[LayerStateType]
    next_position: Tensor  # (batch,): the position the next text token takes
