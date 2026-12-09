import pytest
import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextPLELayer

from qwentorch.model.ngram_embedding import PerLayerEmbedding
from qwentorch.types.model_config import Qwen4TextConfigType
from tests.oracle import share_random_weights


# A second embedding layer would continue the first one's run of primes and hash seeds.
@pytest.mark.parametrize("ple_layer_index", [0, 1])
def test_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig, token_ids: Tensor, ple_layer_index: int) -> None:
    theirs, ours = Qwen4MoeTextPLELayer(oracle_text_config, layer_idx=1, ple_layer_index=ple_layer_index), PerLayerEmbedding(text_config, ple_layer_index)
    # The hashing constants are derived, not learned, so they are compared before the shared weights overwrite them.
    for name, their_constant in theirs.named_buffers():
        assert torch.equal(ours.get_buffer(name), their_constant), name
    share_random_weights(theirs, ours)
    streams = torch.randn(*token_ids.shape, text_config.hc_count * text_config.hidden_size)

    assert_close(ours(streams, token_ids), theirs(streams, token_ids, None))


def test_fed_in_pieces_equals_fed_whole(text_config: Qwen4TextConfigType, token_ids: Tensor, cuts: list[int]) -> None:
    embedding = PerLayerEmbedding(text_config, ple_layer_index=0)
    # The convolution starts at zero, where its window could hold anything.
    torch.nn.init.normal_(embedding.conv1d.weight)
    streams = torch.randn(*token_ids.shape, text_config.hc_count * text_config.hidden_size)
    state = embedding.initial_state(batch_size=2)

    pieces = [embedding(streams_piece, token_ids_piece, state) for streams_piece, token_ids_piece in zip(streams.split(cuts, dim=1), token_ids.split(cuts, dim=1), strict=True)]

    assert_close(torch.cat(pieces, dim=1), embedding(streams, token_ids))
