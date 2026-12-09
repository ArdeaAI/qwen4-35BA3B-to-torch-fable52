import torch
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextGatedResidual

from qwentorch.model.gated_residual import GatedResidual, StreamMixer, inject
from qwentorch.types.model_config import Qwen4TextConfigType
from tests.oracle import share_random_weights


def test_gated_residual_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig) -> None:
    theirs, ours = Qwen4MoeTextGatedResidual(oracle_text_config), GatedResidual(text_config)
    share_random_weights(theirs, ours)
    streams = torch.randn(2, 5, text_config.hc_count * text_config.hidden_size)
    block_output = torch.randn(2, 5, text_config.hidden_size)

    their_block_input, _, their_gates = theirs(streams)
    # The write-back, as the reference's decoder layer spells it out inline.
    their_streams = streams + (block_output.unsqueeze(-2) * their_gates.unsqueeze(-1)).flatten(-2)
    our_block_input, our_gates = ours(streams)

    assert_close(our_block_input, their_block_input)
    assert_close(our_gates, their_gates)
    assert_close(inject(streams, block_output, our_gates), their_streams)


def test_stream_mixer_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig) -> None:
    theirs, ours = Qwen4MoeTextGatedResidual(oracle_text_config, use_combine=False), StreamMixer(text_config)
    share_random_weights(theirs, ours)
    streams = torch.randn(2, 5, text_config.hc_count * text_config.hidden_size)

    assert_close(ours(streams), theirs(streams))
