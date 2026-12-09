import pytest
import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeTextConfig
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

from qwentorch.model.decoder_layer import DecoderLayer
from qwentorch.model.rotary_embedding import RotaryEmbedding
from qwentorch.types.model_config import Qwen4TextConfigType
from tests.oracle import share_random_weights


# Layers 0 and 3 hold the two kinds of sequence mixer; layer 1 also has the n-gram embedding.
@pytest.mark.parametrize("layer_index", [0, 1, 3])
def test_matches_reference(text_config: Qwen4TextConfigType, oracle_text_config: Qwen4MoeTextConfig, token_ids: Tensor, layer_index: int) -> None:
    theirs, ours = Qwen4MoeTextDecoderLayer(oracle_text_config, layer_index), DecoderLayer(text_config, layer_index)
    share_random_weights(theirs, ours)
    streams = torch.randn(*token_ids.shape, text_config.hc_count * text_config.hidden_size)
    cos, sin = RotaryEmbedding(text_config)(torch.arange(token_ids.shape[1]).expand(3, *token_ids.shape))
    token_counts = create_compression_mask(oracle_text_config, streams, attention_mask=None)

    our_streams, *_ = ours(streams, cos, sin, token_ids)

    # Looser than the default: our attention kernel rounds differently from the reference's, and randomly weighted experts amplify that thirtyfold.
    assert_close(our_streams, theirs(streams, (cos, sin), attention_mask=token_counts, ple_input_ids=token_ids), rtol=1e-4, atol=1e-3)


def test_a_layer_with_an_ngram_embedding_needs_token_ids(text_config: Qwen4TextConfigType, token_ids: Tensor) -> None:
    streams = torch.randn(*token_ids.shape, text_config.hc_count * text_config.hidden_size)
    cos, sin = RotaryEmbedding(text_config)(torch.arange(token_ids.shape[1]).expand(3, *token_ids.shape))

    with pytest.raises(ValueError, match="token_ids"):
        DecoderLayer(text_config, layer_index=1)(streams, cos, sin)
