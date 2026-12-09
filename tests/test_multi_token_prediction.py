from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.testing import assert_close

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.model.multi_token_prediction import MultiTokenPredictionHead
from qwentorch.model.sparse_attention import SparseAttention
from qwentorch.types.model_config import Qwen4ConfigType, Qwen4TextConfigType


def random_head(text_config: Qwen4TextConfigType) -> MultiTokenPredictionHead:
    """Every weight random, the norm gains too: as built they are zero, and a norm applied to the wrong thing could pass unnoticed."""
    head = MultiTokenPredictionHead(text_config).eval()
    for parameter in head.parameters():
        nn.init.normal_(parameter, std=0.1)
    return head


def random_inputs(text_config: Qwen4TextConfigType, sequence_length: int) -> tuple[Tensor, Tensor, Tensor]:
    """The body's streams and the embeddings it read, with plain text positions."""
    streams = torch.randn(2, sequence_length, text_config.hc_count * text_config.hidden_size)
    return streams, torch.randn(2, sequence_length, text_config.hidden_size), torch.arange(sequence_length).expand(3, 2, -1)


def test_a_step_joins_the_streams_and_the_next_token_as_the_serving_code_does(text_config: Qwen4TextConfigType) -> None:
    head = random_head(text_config)
    streams, embeddings, position_ids = random_inputs(text_config, 12)

    def gemma_rms_norm(states: Tensor, weight: Tensor) -> Tensor:
        return states * torch.rsqrt(states.pow(2).mean(-1, keepdim=True) + text_config.rms_norm_eps) * (1.0 + weight)

    with torch.no_grad():
        # SGLang's `Qwen4ExpForCausalLMMTP._fuse_residual_linear_shared`, its `GemmaRMSNorm` written out. Each position is given the token after it.
        input_embeds = torch.cat((embeddings[:, 1:], torch.zeros(2, 1, text_config.hidden_size)), dim=1)
        input_embeds = head.fc_embedding(gemma_rms_norm(input_embeds, head.pre_fc_norm_embedding.weight))
        hidden_states = gemma_rms_norm(streams, head.pre_fc_norm_hidden.weight)
        decoder_view = hidden_states.view(*hidden_states.shape[:-1], text_config.hc_count, text_config.hidden_size)
        fused = (input_embeds.unsqueeze(-2) + head.fc_hidden(decoder_view)).view(streams.shape)
        # Then its `Qwen4ExpModel`: the layer, and the mixer where other models have a final norm.
        layer_streams, layer_router_logits, _ = head.layers[0](fused, *head.rotary_emb(position_ids))

        (hidden_states,), (router_logits,), _ = head(streams, embeddings, position_ids, step_count=1)

    assert_close(hidden_states, head.hyper_connection_mixer(layer_streams))
    assert_close(router_logits, layer_router_logits)


def test_step_k_of_a_draft_is_told_the_k_tokens_after_its_position_and_none_later(micro_config: Qwen4ConfigType) -> None:
    model = ConditionalGenerationModel(micro_config).eval()
    token_ids = torch.randint(0, micro_config.text_config.vocab_size, (1, 40))

    def first_positions_changed(changed_index: int) -> list[int]:
        """Where the next-token scores, then each draft step's, first differ once one token is changed."""
        changed_token_ids = token_ids.clone()
        changed_token_ids[0, changed_index] = (token_ids[0, changed_index] + 1) % micro_config.text_config.vocab_size
        with torch.no_grad():
            logits, _, _, draft_logits = model.forward_with_drafts(token_ids, (), draft_step_count=3)
            changed_logits, _, _, changed_draft_logits = model.forward_with_drafts(changed_token_ids, (), draft_step_count=3)
        return [
            int(((scores - changed_scores).abs().amax(-1)[0] > 1e-6).nonzero()[0])
            for scores, changed_scores in zip((logits, *draft_logits), (changed_logits, *changed_draft_logits))
        ]

    # Step k reads exactly k tokens on: one further and it would change a position early, one fewer and a position late.
    assert first_positions_changed(30) == [30, 29, 28, 27]
    # The first position has no earlier one to attend to. Its later steps know the second token only through the first step's streams.
    assert first_positions_changed(1) == [1, 0, 0, 0]


def test_the_head_rotates_positions_by_its_own_theta(text_config: Qwen4TextConfigType) -> None:
    other_theta = replace(text_config, mtp=replace(text_config.mtp, rope_theta=100.0))

    assert not torch.equal(MultiTokenPredictionHead(other_theta).rotary_emb.inv_freq, MultiTokenPredictionHead(text_config).rotary_emb.inv_freq)


def test_later_steps_attend_where_the_first_steps_indexer_pointed(text_config: Qwen4TextConfigType) -> None:
    head = random_head(text_config)
    (attention,) = (module for module in head.modules() if isinstance(module, SparseAttention))
    indexer_runs, reused_traces = [], []
    attention.indexer.register_forward_hook(lambda *_: indexer_runs.append(1))
    attention.register_forward_pre_hook(lambda _, arguments: reused_traces.append(arguments[4]))

    with torch.no_grad():
        # Longer than the indexer's budget, so there is a selection to share.
        hidden_states, router_logits, (trace,) = head(*random_inputs(text_config, 150), step_count=3)

    assert len(hidden_states) == len(router_logits) == 3
    assert len(indexer_runs) == 1 and not trace.is_visible[:, -1].all()
    assert reused_traces[0] is None and reused_traces[1] is trace and reused_traces[2] is trace


def test_no_steps_draft_nothing(text_config: Qwen4TextConfigType) -> None:
    assert random_head(text_config)(*random_inputs(text_config, 12), step_count=0) == ([], [], [])
