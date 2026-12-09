"""Next-token sampling: temperature, top-k, top-p."""

import torch
from torch import Tensor

from qwentorch.types.generation_config import GenerationConfigType


def sample_next_token(logits: Tensor, config: GenerationConfigType) -> Tensor:
    """Draws the next token of each sequence.

    Args:
        logits: (batch, vocab_size) scores for the next token.
        config: How to narrow and reshape the distribution before drawing from it.

    Returns:
        (batch,) token ids.
    """
    if config.temperature == 0:
        return logits.argmax(-1)
    # Likeliest first. Unlikely tokens are cut because, added up over a long text, drawing one of them is likely and derails it.
    top_logits, top_token_ids = logits.float().topk(min(config.top_k, logits.shape[-1]), dim=-1)
    probabilities = (top_logits / config.temperature).softmax(-1)
    # A token stays while the tokens likelier than it have not reached top_p between them.
    probabilities = probabilities.masked_fill(probabilities.cumsum(-1) - probabilities >= config.top_p, 0.0)
    return top_token_ids.gather(-1, torch.multinomial(probabilities, 1)).squeeze(-1)
