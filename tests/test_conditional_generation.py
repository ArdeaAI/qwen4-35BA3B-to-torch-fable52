import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeForConditionalGeneration

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.model_config import Qwen4ConfigType
from tests.oracle import CONFIGS_DIRECTORY, load_checkpoint_tensor_shapes, load_oracle_config

# Checkpoint tensors with no module yet: the vision tower and the multi-token prediction head.
UNBUILT_PREFIXES = ("model.visual.", "mtp.")


def test_logits_match_reference(config: Qwen4ConfigType, token_ids: Tensor) -> None:
    theirs, ours = Qwen4MoeForConditionalGeneration(load_oracle_config("tiny")).eval(), ConditionalGenerationModel(config).eval()
    ours.load_state_dict({name: tensor for name, tensor in theirs.state_dict().items() if not name.startswith(UNBUILT_PREFIXES)})

    with torch.no_grad():
        our_logits, router_logits = ours(token_ids)
        their_logits = theirs(input_ids=token_ids).logits

    assert_close(our_logits, their_logits)
    assert router_logits.shape == (config.text_config.num_hidden_layers, token_ids.numel(), config.text_config.num_experts)


def test_tensor_names_and_shapes_match_the_checkpoint() -> None:
    config = Qwen4ConfigType.from_json((CONFIGS_DIRECTORY / "qwen4-35b-a3b.json").read_text())
    # Shapes without storage: the real weights would not fit in memory.
    with torch.device("meta"):
        model = ConditionalGenerationModel(config)

    our_shapes = {name: list(tensor.shape) for name, tensor in model.state_dict().items()}

    assert our_shapes == {name: shape for name, shape in load_checkpoint_tensor_shapes().items() if not name.startswith(UNBUILT_PREFIXES)}


def test_initialization_matches_reference(config: Qwen4ConfigType) -> None:
    their_parameters = dict(Qwen4MoeForConditionalGeneration(load_oracle_config("tiny")).named_parameters())

    for name, ours in ConditionalGenerationModel(config).named_parameters():
        theirs = their_parameters[name]
        if theirs.std() == 0:
            assert torch.equal(ours, theirs), name
        else:
            # Two independent random draws: their spreads agree to within five standard errors.
            assert_close(ours.std(), theirs.std(), rtol=5 / theirs.numel() ** 0.5, atol=0, msg=name)
