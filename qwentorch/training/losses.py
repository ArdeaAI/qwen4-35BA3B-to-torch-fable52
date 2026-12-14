"""Training losses: next-token cross-entropy (also for drafted tokens and the surprise readout), the router load-balancing auxiliary, and the indexer's imitation of attention."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from qwentorch.types.batch import IGNORED_LABEL
from qwentorch.types.indexer_trace import IndexerTraceType


def next_token_loss(logits: Tensor, labels: Tensor) -> Tensor:
    """Cross-entropy of each position's prediction against the token that follows it.

    Args:
        logits: (batch, sequence, vocab_size).
        labels: (batch, sequence), `IGNORED_LABEL` where the token is not a target.
    """
    return F.cross_entropy(logits[:, :-1].flatten(0, 1).float(), labels[:, 1:].flatten(), ignore_index=IGNORED_LABEL)


def draft_loss(draft_logits: Sequence[Tensor], labels: Tensor) -> Tensor:
    """`next_token_loss` for the multi-token prediction head, averaged over its draft steps. Zero when nothing was drafted.

    Args:
        draft_logits: Per step, (batch, sequence, vocab_size): step k's prediction at a position is for the token k + 1 places on.
        labels: (batch, sequence), as for `next_token_loss`.
    """
    # Step k's last k positions drafted with no token left to read. Without them, a prediction and its target line up as in `next_token_loss`.
    step_losses = [next_token_loss(logits[:, :-step], labels[:, step:]) for step, logits in enumerate(draft_logits, start=1)]
    return sum(step_losses, start=labels.new_zeros((), dtype=torch.float)) / max(len(step_losses), 1)


def readout_loss(readout_logits: Tensor, labels: Tensor) -> Tensor:
    """`next_token_loss` for the surprise feedback's readout, whose logits already stop one position short of the sequence.

    The readout is cut off from the rest of the model, so this loss trains the readout alone.

    Args:
        readout_logits: (batch, sequence - 1, vocab_size): at a position, the score for the token that follows.
        labels: (batch, sequence), as for `next_token_loss`.
    """
    return F.cross_entropy(readout_logits.flatten(0, 1).float(), labels[:, 1:].flatten(), ignore_index=IGNORED_LABEL)


def load_balancing_loss(router_logits: Tensor, experts_per_token: int) -> Tensor:
    """Switch Transformer's penalty on lopsided routing: `experts_per_token` when every expert gets an equal share, more when a few are favored.

    How often an expert is picked has no gradient. The router's probabilities do, so the loss moves probability from busy experts to idle ones.

    Args:
        router_logits: (layers, tokens, num_experts).
        experts_per_token: How many experts each token is routed to.
    """
    probabilities = router_logits.float().softmax(-1)
    is_picked = probabilities.new_zeros(probabilities.shape).scatter(-1, probabilities.topk(experts_per_token, dim=-1).indices, 1.0)
    return (is_picked.mean((0, 1)) * probabilities.mean((0, 1))).sum() * router_logits.shape[-1]


def indexer_imitation_loss(trace: IndexerTraceType) -> Tensor:
    """KL divergence from the attention a query paid across its selected blocks to the indexer's softmax over the same blocks.

    The indexer's only training signal: it learns to score highest the blocks attention finds most useful.
    """
    is_selected = trace.block_scores.isfinite()
    # The first queries of a sequence have no finished block to select, so nothing to learn from.
    has_selection = is_selected.any(-1)
    block_scores, block_attention, is_selected = trace.block_scores[has_selection], trace.block_attention[has_selection], is_selected[has_selection]
    target = F.normalize(block_attention * is_selected, p=1, dim=-1)
    log_prediction = block_scores.log_softmax(-1).masked_fill(~is_selected, 0.0)
    return F.kl_div(log_prediction, target, reduction="sum") / has_selection.sum().clamp(min=1)
