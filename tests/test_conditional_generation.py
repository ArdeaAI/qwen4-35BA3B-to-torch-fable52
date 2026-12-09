import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeForConditionalGeneration

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.model_config import Qwen4ConfigType
from tests.oracle import CONFIGS_DIRECTORY, load_checkpoint_tensor_shapes, pack_images_for_reference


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


def test_cached_logits_equal_uncached(ported_model: ConditionalGenerationModel, token_ids_with_images: Tensor, images: list[Tensor], cuts: list[int]) -> None:
    cache = ported_model.initial_cache(batch_size=2)

    with torch.no_grad():
        whole_logits, *_ = ported_model(token_ids_with_images, images)
        # Every image sits in the first piece, as in a prompt.
        pieces = [ported_model(piece, images if index == 0 else (), cache)[0] for index, piece in enumerate(token_ids_with_images.split(cuts, dim=1))]

    assert_close(torch.cat(pieces, dim=1), whole_logits, rtol=1e-4, atol=1e-5)
    # An image moves the position on by its longer side: the first sequence's 2 x 3 tokens count as 3.
    assert cache.next_position.tolist() == [147, 150]


def test_drafting_adds_the_heads_router_logits_and_indexer_trace_to_the_bodys(ported_model: ConditionalGenerationModel, token_ids: Tensor) -> None:
    with torch.no_grad():
        logits, router_logits, indexer_traces = ported_model(token_ids)
        drafted_logits, drafted_router_logits, drafted_indexer_traces, draft_logits = ported_model.forward_with_drafts(token_ids, (), draft_step_count=2)

    assert_close(drafted_logits, logits)
    # One layer in the head, run once per step.
    assert len(drafted_router_logits) == len(router_logits) + 2 and torch.equal(drafted_router_logits[:-2], router_logits)
    assert len(drafted_indexer_traces) == len(indexer_traces) + 1
    assert [step_logits.shape for step_logits in draft_logits] == [logits.shape] * 2


def test_tensor_names_and_shapes_match_the_checkpoint() -> None:
    config = Qwen4ConfigType.from_json((CONFIGS_DIRECTORY / "qwen4-35b-a3b.json").read_text())
    # Shapes without storage: the real weights would not fit in memory.
    with torch.device("meta"):
        model = ConditionalGenerationModel(config)

    our_shapes = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}

    assert our_shapes == load_checkpoint_tensor_shapes()


def test_initialization_matches_reference(reference_model: Qwen4MoeForConditionalGeneration, config: Qwen4ConfigType) -> None:
    their_parameters = dict(reference_model.named_parameters())

    for name, ours in ConditionalGenerationModel(config).model.named_parameters(prefix="model"):
        theirs = their_parameters[name]
        if theirs.std() == 0:
            assert torch.equal(ours, theirs), name
        elif theirs.numel() >= 100:
            # Two independent random draws: their spreads agree to within five standard errors.
            # Smaller parameters (the eight decay rates of a DeltaNet layer) are too few draws to compare.
            assert_close(ours.std(), theirs.std(), rtol=5 / theirs.numel() ** 0.5, atol=0, msg=name)


def test_the_drafting_head_starts_like_the_body(config: Qwen4ConfigType) -> None:
    """The reference has no multi-token prediction head to hold ours to. Its layer and mixer are held to the body's, built the same way."""
    model = ConditionalGenerationModel(config)
    head, body = model.mtp, model.model.language_model

    assert not head.pre_fc_norm_embedding.weight.any() and not head.pre_fc_norm_hidden.weight.any()
    for linear in (head.fc_embedding, head.fc_hidden):
        assert_close(linear.weight.std(), torch.tensor(config.text_config.initializer_range), rtol=5 / linear.weight.numel() ** 0.5, atol=0)
    # Layer 3 is the body's first sparse-attention layer.
    for ours, twin_module in ((head.layers[0], body.layers[3]), (head.hyper_connection_mixer, body.hyper_connection_mixer)):
        for (name, parameter), twin in zip(ours.named_parameters(), twin_module.parameters(), strict=True):
            if twin.std() == 0:
                assert torch.equal(parameter, twin), name
            elif twin.numel() >= 100:
                assert_close(parameter.std(), twin.std(), rtol=5 / twin.numel() ** 0.5, atol=0, msg=name)
