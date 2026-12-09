"""What a sparse-attention layer reports about its indexer, for the loss that trains it."""

from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True, kw_only=True)
class IndexerTraceType:
    is_visible: Tensor  # (batch, sequence, tokens so far): whether the query may attend to the token
    block_scores: Tensor  # (batch, sequence, blocks): the indexer's score for each block a query selected, -inf for the rest
    block_attention: Tensor  # (batch, sequence, blocks): the attention each block then drew, cut off from the gradient
