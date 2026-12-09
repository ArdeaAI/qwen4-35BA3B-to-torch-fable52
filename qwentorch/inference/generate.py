"""Autoregressive generation loop over the decoding cache."""

from collections.abc import Collection, Iterator, Sequence

import torch
from torch import Tensor

from qwentorch.inference.sampling import sample_next_token
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.generation_config import GenerationConfigType


@torch.no_grad()
def generate(model: ConditionalGenerationModel, token_ids: Tensor, images: Sequence[Tensor], config: GenerationConfigType, stop_token_ids: Collection[int] = ()) -> Iterator[int]:
    """Continues a sequence, one token at a time.

    The model reads the prompt once. After that it reads only the token just drawn: the cache holds what it needs of everything before.

    Args:
        model: In evaluation mode.
        token_ids: (sequence,) the prompt, at least one token.
        images: The images that the prompt's image tokens stand for, see `MultimodalModel.forward`.
        config: How much to generate and how to pick each token.
        stop_token_ids: Drawing one of these ends the continuation. It is not yielded.

    Yields:
        The new tokens, as they are drawn.
    """
    cache = model.initial_cache(batch_size=1)
    unread, unread_images = token_ids[None], images
    for _ in range(config.max_new_tokens):
        logits, _, _ = model(unread, unread_images, cache)
        next_token = sample_next_token(logits[:, -1], config)
        if int(next_token) in stop_token_ids:
            return
        yield int(next_token)
        unread, unread_images = next_token[:, None], ()
