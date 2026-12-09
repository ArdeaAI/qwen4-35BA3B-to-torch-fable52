import pytest
import torch
from torch import Tensor
from transformers import Qwen4MoeForConditionalGeneration

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.model.multimodal_model import mixed_sequence_positions
from qwentorch.types.model_config import Qwen4ConfigType


def test_positions_match_reference(reference_model: Qwen4MoeForConditionalGeneration, config: Qwen4ConfigType, token_ids_with_images: Tensor) -> None:
    is_image_token = token_ids_with_images == config.image_token_id
    token_grids = [(2, 3), (1, 2), (3, 1)]
    # The reference counts patches, two to an image token along each side.
    image_grid_thw = torch.tensor([[1, 2 * rows, 2 * columns] for rows, columns in token_grids])

    # The reference annotates its arguments with torch's legacy typed-tensor classes.
    their_positions, _ = reference_model.model.get_rope_index(token_ids_with_images, is_image_token.int(), image_grid_thw)  # ty: ignore[invalid-argument-type]

    assert torch.equal(mixed_sequence_positions(is_image_token, token_grids), their_positions)


def test_image_tokens_must_match_images(ported_model: ConditionalGenerationModel, token_ids_with_images: Tensor, images: list[Tensor]) -> None:
    with pytest.raises(ValueError, match="11 image tokens, the images need 8"):
        ported_model(token_ids_with_images, images[:2])
