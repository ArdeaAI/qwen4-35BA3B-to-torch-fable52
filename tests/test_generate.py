import pytest
import torch
from torch import Tensor

from qwentorch.inference.generate import generate
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.generation_config import GenerationConfigType


@pytest.fixture
def prompt(token_ids_with_images: Tensor, images: list[Tensor]) -> tuple[Tensor, list[Tensor]]:
    """Twenty tokens that open with an image, and that image."""
    return token_ids_with_images[1, :20], images[2:]


def test_equals_rereading_the_whole_sequence_for_every_token(ported_model: ConditionalGenerationModel, prompt: tuple[Tensor, list[Tensor]]) -> None:
    token_ids, images = prompt

    generated = list(generate(ported_model, token_ids, images, GenerationConfigType(max_new_tokens=12, temperature=0)))

    with torch.no_grad():
        for _ in range(12):
            logits, *_ = ported_model(token_ids[None], images)
            token_ids = torch.cat((token_ids, logits[0, -1:].argmax(-1)))
    assert generated == token_ids[-12:].tolist()


def test_ends_before_a_stop_token_or_at_the_limit(ported_model: ConditionalGenerationModel, prompt: tuple[Tensor, list[Tensor]]) -> None:
    config = GenerationConfigType(max_new_tokens=12)
    torch.manual_seed(0)
    unstopped = list(generate(ported_model, *prompt, config))

    torch.manual_seed(0)
    stopped = list(generate(ported_model, *prompt, config, stop_token_ids={unstopped[6]}))

    assert len(unstopped) == 12
    assert stopped == unstopped[: unstopped.index(unstopped[6])]


def test_tracks_no_gradients_and_leaves_them_on_for_its_caller(ported_model: ConditionalGenerationModel, prompt: tuple[Tensor, list[Tensor]]) -> None:
    logits_track_gradients = []
    hook = ported_model.lm_head.register_forward_hook(lambda module, inputs, logits: logits_track_gradients.append(logits.requires_grad))
    tokens = generate(ported_model, *prompt, GenerationConfigType(max_new_tokens=2))

    try:
        next(tokens)
    finally:
        hook.remove()

    assert logits_track_gradients == [False]
    # Between two tokens the generator is paused inside its own no-gradient block.
    assert torch.is_grad_enabled()
