import math

import torch
from torch import Tensor
from torch.testing import assert_close
from transformers import Qwen4MoeForConditionalGeneration

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.training.losses import indexer_imitation_loss, load_balancing_loss, next_token_loss
from qwentorch.types.batch import IGNORED_LABEL
from qwentorch.types.indexer_trace import IndexerTraceType
from qwentorch.types.model_config import Qwen4ConfigType


def test_losses_match_reference(reference_model: Qwen4MoeForConditionalGeneration, ported_model: ConditionalGenerationModel, config: Qwen4ConfigType, token_ids: Tensor) -> None:
    labels = token_ids.clone()
    labels[:, :20] = IGNORED_LABEL

    with torch.no_grad():
        logits, router_logits, _ = ported_model(token_ids)
        theirs = reference_model(input_ids=token_ids, labels=labels, output_router_logits=True)
    load_balancing = load_balancing_loss(router_logits, config.text_config.num_experts_per_tok)

    assert_close(load_balancing, theirs.aux_loss)
    assert_close(next_token_loss(logits, labels) + config.text_config.router_aux_loss_coef * load_balancing, theirs.loss)


def test_load_balancing_loss_is_experts_per_token_when_even_and_more_when_lopsided() -> None:
    favoring_two_experts = torch.tensor([4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).expand(2, 50, 8)

    assert load_balancing_loss(torch.zeros(2, 50, 8), experts_per_token=2) == 2
    assert load_balancing_loss(favoring_two_experts, experts_per_token=2) > 7


def test_indexer_imitation_loss_is_the_divergence_over_selected_blocks() -> None:
    # The first query selected two blocks, the second none: it has nothing to learn and is left out of the mean.
    trace = IndexerTraceType(
        block_scores=torch.tensor([[[2.0, 1.0, -torch.inf], [-torch.inf, -torch.inf, -torch.inf]]]),
        block_attention=torch.tensor([[[0.2, 0.2, 0.5], [0.0, 0.0, 0.9]]]),
    )

    # Attention splits evenly over the two selected blocks, while the indexer's softmax gives the first e / (1 + e).
    indexer_share = math.e / (1 + math.e)
    expected = 0.5 * math.log(0.5 / indexer_share) + 0.5 * math.log(0.5 / (1 - indexer_share))
    assert_close(indexer_imitation_loss(trace), torch.tensor(expected))


def test_indexer_imitation_loss_vanishes_when_scores_follow_attention_and_never_moves_unselected_blocks() -> None:
    block_attention = torch.rand(2, 10, 6)
    is_selected = torch.rand(2, 10, 6) > 0.3
    agreeing = IndexerTraceType(block_scores=block_attention.log().masked_fill(~is_selected, -torch.inf), block_attention=block_attention)
    block_scores = torch.randn(2, 10, 6).masked_fill(~is_selected, -torch.inf).requires_grad_()

    indexer_imitation_loss(IndexerTraceType(block_scores=block_scores, block_attention=block_attention)).backward()

    assert_close(indexer_imitation_loss(agreeing), torch.tensor(0.0), rtol=0, atol=1e-6)
    assert block_scores.grad is not None and block_scores.grad.isfinite().all()
    assert block_scores.grad[is_selected].abs().sum() > 0 and block_scores.grad[~is_selected].abs().sum() == 0


def test_indexers_learn_from_imitation_alone_and_nothing_else_does(micro_config: Qwen4ConfigType) -> None:
    model = ConditionalGenerationModel(micro_config)
    token_ids = torch.randint(0, micro_config.text_config.vocab_size, (2, 48))
    names, parameters = zip(*model.named_parameters())

    logits, _, indexer_traces = model(token_ids)
    imitation_loss = torch.stack([indexer_imitation_loss(trace) for trace in indexer_traces]).sum()
    imitation_gradients = torch.autograd.grad(imitation_loss, parameters, allow_unused=True, retain_graph=True)
    next_token_gradients = torch.autograd.grad(next_token_loss(logits, token_ids), parameters, allow_unused=True)

    def learners(gradients: tuple[Tensor | None, ...]) -> set[str]:
        # Anything but exact zeros counts, so a gradient gone NaN cannot pass for none at all.
        return {name for name, gradient in zip(names, gradients) if gradient is not None and not (gradient == 0).all()}

    indexer_parameters = {name for name in names if ".indexer." in name}
    assert indexer_parameters and learners(imitation_gradients) == indexer_parameters
    assert not learners(next_token_gradients) & indexer_parameters
