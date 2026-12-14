"""The override-recall task's sequences, drawn on demand. Nothing is downloaded or kept on disk. See `OverrideRecallTaskType`."""

from collections.abc import Iterator

import torch
from torch import Tensor

from qwentorch.types.batch import BatchType
from qwentorch.types.experiment import OverrideRecallBatchType, OverrideRecallTaskType


def rule_values(task: OverrideRecallTaskType) -> Tensor:
    """The rule: every key's value (key_count,), as an index among the values. The same on every call."""
    return torch.randint(task.value_count, (task.key_count,), generator=torch.Generator().manual_seed(task.world_seed))


def sample_sequences(task: OverrideRecallTaskType, sequence_count: int, pair_count: int, generator: torch.Generator) -> OverrideRecallBatchType:
    """Draws sequences of key-value pairs, each sequence with its own exceptions to the rule.

    Args:
        task: The rule, and how often a sequence breaks it.
        sequence_count: How many sequences.
        pair_count: Pairs per sequence: a sequence is twice as many tokens.
        generator: The only source of randomness, so the same seed draws the same sequences.
    """
    rule = rule_values(task)
    # Each sequence's exception keys are distinct, and each takes any value but the rule's.
    exception_keys = torch.rand(sequence_count, task.key_count, generator=generator).argsort(-1)[:, : task.exception_count]
    offsets = torch.randint(1, task.value_count, exception_keys.shape, generator=generator)
    exception_values = (rule[exception_keys] + offsets) % task.value_count

    draws_exception = torch.rand(sequence_count, pair_count, generator=generator) < task.exception_rate
    drawn_exception = torch.randint(task.exception_count, (sequence_count, pair_count), generator=generator)
    any_key = torch.randint(task.key_count, (sequence_count, pair_count), generator=generator)
    keys = torch.where(draws_exception, exception_keys.gather(1, drawn_exception), any_key)

    # A key drawn from all keys can be an exception too, so membership is looked up, not taken from the draw.
    matches = keys.unsqueeze(-1) == exception_keys.unsqueeze(1)
    is_exception = matches.any(-1)
    values = torch.where(is_exception, (matches * exception_values.unsqueeze(1)).sum(-1), rule[keys])
    appeared_before = (keys.unsqueeze(-1) == keys.unsqueeze(-2)).tril(-1).any(-1)
    # Indices into `PAIR_KINDS`: 0 follows the rule, 1 is an exception's first appearance, 2 a repeat of one.
    pair_kinds = is_exception.long() + (is_exception & appeared_before).long()

    token_ids = torch.stack((task.first_token_id + keys, task.first_token_id + task.key_count + values), dim=-1).flatten(1)
    return OverrideRecallBatchType(batch=BatchType(token_ids=token_ids, labels=token_ids.clone(), images=[]), pair_kinds=pair_kinds)


def endless_sequences(task: OverrideRecallTaskType, batch_size: int, pair_count: int, generator: torch.Generator) -> Iterator[BatchType]:
    """Training batches without end, every sequence new."""
    while True:
        yield sample_sequences(task, batch_size, pair_count, generator).batch
