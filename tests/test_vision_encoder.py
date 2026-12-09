import pytest
import torch
from torch.testing import assert_close
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel

from qwentorch.model.vision_encoder import VisionEncoder
from qwentorch.types.model_config import Qwen4ConfigType
from tests.oracle import load_oracle_vision_config, pack_images_for_reference, share_random_weights


# The second image has more rows than the learned position grid, which then stretches instead of shrinking.
@pytest.mark.parametrize(("height", "width"), [(64, 96), (320, 64)])
def test_matches_reference(config: Qwen4ConfigType, height: int, width: int) -> None:
    theirs, ours = Qwen4MoeVisionModel(load_oracle_vision_config("tiny")).eval(), VisionEncoder(config.vision_config).eval()
    share_random_weights(theirs, ours)
    image = torch.randn(3, height, width)

    with torch.no_grad():
        our_tokens = ours(image)
        their_tokens = theirs(*pack_images_for_reference([image], config.vision_config)).pooler_output

    assert our_tokens.shape == (height // 32, width // 32, config.vision_config.out_hidden_size)
    # Under these random weights tokens average 10 in size, and the reference sums in another order: it lists patches merge square by merge square.
    assert_close(our_tokens.flatten(0, 1), their_tokens, rtol=1e-5, atol=1e-4)


def test_rejects_an_image_that_leaves_a_partial_token(config: Qwen4ConfigType) -> None:
    with pytest.raises(ValueError, match="multiples of 32"):
        VisionEncoder(config.vision_config)(torch.randn(3, 64, 80))
