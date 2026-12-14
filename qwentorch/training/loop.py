"""Training loop: steps the model over batches and yields training events."""

import time
from collections.abc import Iterator, Sequence

import torch
from torch import nn

from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.model.sparse_attention import Indexer
from qwentorch.model.surprise_feedback import SurpriseFeedback
from qwentorch.training.losses import draft_loss, indexer_imitation_loss, load_balancing_loss, next_token_loss, readout_loss
from qwentorch.training.optimizer import build_optimizer, learning_rate_at
from qwentorch.types.batch import BatchType
from qwentorch.types.model_config import Qwen4TextConfigType
from qwentorch.types.run import TrainingStepType
from qwentorch.types.training_config import TrainingConfigType


def _set_dense_attention(model: nn.Module, is_dense: bool) -> None:
    for module in model.modules():
        if isinstance(module, Indexer):
            module.selects_every_block = is_dense


@torch.no_grad()
def _validation_loss(model: ConditionalGenerationModel, batches: Sequence[BatchType], device: torch.device) -> float:
    model.eval()
    losses = [next_token_loss(model(batch.token_ids, batch.images)[0], batch.labels).item() for batch in (batch.to(device) for batch in batches)]
    model.train()
    return sum(losses) / len(losses)


def train(
    model: ConditionalGenerationModel,
    text_config: Qwen4TextConfigType,
    batches: Iterator[BatchType],
    validation_batches: Sequence[BatchType],
    config: TrainingConfigType,
    device: torch.device,
) -> Iterator[TrainingStepType]:
    """Trains the model, yielding each step's measurements as it finishes.

    Sparse attention starts dense: for the first `dense_attention_step_count` steps a query attends to its whole past,
    and the indexers learn from where that attention goes. Then the budget applies and attention sees only what they select.

    The losses add up to one objective, yet stay apart in effect: the indexers learn from the imitation loss alone,
    and nothing else learns from it. The drafts' loss teaches the multi-token prediction head, and the body through it:
    the body's streams have to hold what predicts the tokens after the next one too.
    A model with surprise feedback adds its readout's loss, which trains the readout and nothing else.

    Args:
        model: Already on `device`.
        text_config: Sets how many experts a token is routed to and the weight of the load-balancing loss.
        batches: At least `step_count` training batches.
        validation_batches: Held-out batches, all measured each time.
        config: The schedule and the optimizer's settings.
        device: Where batches are moved to.

    Raises:
        FloatingPointError: The loss stopped being a finite number.
    """
    optimizer = build_optimizer(model, config)
    # Clipped apart from the rest, so the readout's gradient never changes how far the model itself moves:
    # were the feedback withheld, the model would train exactly as one built without it.
    readout_parameters = [parameter for module in model.modules() if isinstance(module, SurpriseFeedback) for parameter in module.readout_parameters()]
    model_parameters = [parameter for parameter in model.parameters() if all(parameter is not readout_parameter for readout_parameter in readout_parameters)]
    model.train()
    for step, batch in zip(range(1, config.step_count + 1), batches):
        started = time.perf_counter()
        attention_is_dense = step <= config.dense_attention_step_count
        if step in (1, config.dense_attention_step_count + 1):
            _set_dense_attention(model, attention_is_dense)
        for group in optimizer.param_groups:
            group["lr"] = learning_rate_at(step, config)

        batch = batch.to(device)
        logits, router_logits, indexer_traces, draft_logits, readout_logits = model.forward_with_readout(batch.token_ids, batch.images, config.draft_step_count)
        next_token = next_token_loss(logits, batch.labels)
        drafts = draft_loss(draft_logits, batch.labels)
        load_balancing = load_balancing_loss(router_logits, text_config.num_experts_per_tok)
        indexer = sum((indexer_imitation_loss(trace) for trace in indexer_traces), start=logits.new_zeros(())) / max(len(indexer_traces), 1)
        loss = next_token + config.draft_loss_weight * drafts + text_config.router_aux_loss_coef * load_balancing + indexer
        readout = readout_loss(readout_logits, batch.labels) if readout_logits is not None else None
        if readout is not None:
            loss = loss + readout
        if not loss.isfinite():
            raise FloatingPointError(f"the loss is {loss.item()} at step {step}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model_parameters, config.gradient_clip_norm)
        if readout_parameters:
            nn.utils.clip_grad_norm_(readout_parameters, config.gradient_clip_norm)
        optimizer.step()

        measured = {"next_token_loss": next_token.item(), "load_balancing_loss": load_balancing.item(), "indexer_loss": indexer.item()}
        measured["draft_loss"] = drafts.item() if draft_logits else None
        measured["readout_loss"] = readout.item() if readout is not None else None
        tokens_per_second = batch.token_ids.numel() / (time.perf_counter() - started)
        validates = step % config.validate_every == 0 or step == config.step_count
        yield TrainingStepType(
            step=step,
            **measured,
            learning_rate=optimizer.param_groups[0]["lr"],
            tokens_per_second=tokens_per_second,
            image_count=len(batch.images),
            attention_is_dense=attention_is_dense,
            validation_loss=_validation_loss(model, validation_batches, device) if validates else None,
        )
