import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeForConditionalGeneration

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.model_config import Qwen4ConfigType
from tests.oracle import CONFIGS_DIRECTORY, load_checkpoint_tensor_shapes, pack_images_for_reference

# Checkpoint tensors with no module yet: the multi-token prediction head.
UNBUILT_PREFIXES = ("mtp.",)


def test_text_logits_match_reference(
    reference_model: Qwen4MoeForConditionalGeneration, ported_model: ConditionalGenerationModel, config: Qwen4ConfigType, token_ids: Tensor
) -> None:
    with torch.no_grad():
        our_logits, router_logits, _ = ported_model(token_ids)
        their_logits = reference_model(input_ids=token_ids).logits

    assert_close(our_logits, their_logits)
    assert router_logits.shape == (config.text_config.num_hidden_layers, token_ids.numel(), config.text_config.num_experts)


def test_multimodal_logits_match_reference(
    reference_model: Qwen4MoeForConditionalGeneration, ported_model: ConditionalGenerationModel, config: Qwen4ConfigType, token_ids_with_images: Tensor, images: list[Tensor]
) -> None:
    pixel_values, image_grid_thw = pack_images_for_reference(images, config.vision_config)
    mm_token_type_ids = (token_ids_with_images == config.image_token_id).int()

    with torch.no_grad():
        our_logits, *_ = ported_model(token_ids_with_images, images)
        their_logits = reference_model(input_ids=token_ids_with_images, pixel_values=pixel_values, image_grid_thw=image_grid_thw, mm_token_type_ids=mm_token_type_ids).logits

    assert_close(our_logits, their_logits)


def test_tensor_names_and_shapes_match_the_checkpoint() -> None:
    config = Qwen4ConfigType.from_json((CONFIGS_DIRECTORY / "qwen4-35b-a3b.json").read_text())
    # Shapes without storage: the real weights would not fit in memory.
    with torch.device("meta"):
        model = ConditionalGenerationModel(config)

    our_shapes = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}

    assert our_shapes == {name: shape for name, shape in load_checkpoint_tensor_shapes().items() if not name.startswith(UNBUILT_PREFIXES)}


def test_initialization_matches_reference(reference_model: Qwen4MoeForConditionalGeneration, config: Qwen4ConfigType) -> None:
    their_parameters = dict(reference_model.named_parameters())

    for name, ours in ConditionalGenerationModel(config).named_parameters():
        theirs = their_parameters[name]
        if theirs.std() == 0:
            assert torch.equal(ours, theirs), name
        elif theirs.numel() >= 100:
            # Two independent random draws: their spreads agree to within five standard errors.
            # Smaller parameters (the eight decay rates of a DeltaNet layer) are too few draws to compare.
            assert_close(ours.std(), theirs.std(), rtol=5 / theirs.numel() ** 0.5, atol=0, msg=name)
