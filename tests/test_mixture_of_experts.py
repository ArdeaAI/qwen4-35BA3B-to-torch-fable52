import torch
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextSparseMoeBlock

from qwentorch.model.mixture_of_experts import MixtureOfExperts
from qwentorch.types.model_config import Qwen4TextConfigType
from tests.oracle import share_random_weights


def test_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig) -> None:
    theirs, ours = Qwen4MoeTextSparseMoeBlock(oracle_text_config), MixtureOfExperts(text_config)
    share_random_weights(theirs, ours)
    states = torch.randn(2, 12, text_config.hidden_size)

    output, router_logits = ours(states)

    assert_close(output, theirs(states))
    assert_close(router_logits, theirs.gate(states)[0])
