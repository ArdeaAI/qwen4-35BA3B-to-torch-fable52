from typing import Any

import pytest
import torch

from qwentorch.data.override_recall import endless_sequences, rule_values, sample_sequences
from qwentorch.types.experiment import PAIR_KINDS, OverrideRecallTaskType

RULE, FIRST_EXCEPTION, REPEAT_EXCEPTION = range(len(PAIR_KINDS))


@pytest.fixture
def task() -> OverrideRecallTaskType:
    """Small enough that keys repeat within a sequence, by exception and by chance."""
    return OverrideRecallTaskType(key_count=24, value_count=10, exception_count=3)


def test_a_sequence_alternates_keys_and_values_and_every_token_is_a_target(task: OverrideRecallTaskType) -> None:
    sample = sample_sequences(task, sequence_count=5, pair_count=40, generator=torch.Generator().manual_seed(0))
    keys, values = sample.batch.token_ids[:, 0::2], sample.batch.token_ids[:, 1::2]

    assert sample.batch.token_ids.shape == (5, 80) and sample.pair_kinds.shape == (5, 40)
    assert keys.min() >= task.first_token_id and keys.max() < task.first_token_id + task.key_count
    assert values.min() >= task.first_token_id + task.key_count and values.max() < task.vocab_size
    assert torch.equal(sample.batch.labels, sample.batch.token_ids) and sample.batch.images == []


def test_values_follow_the_rule_except_at_each_sequences_own_exceptions(task: OverrideRecallTaskType) -> None:
    sample = sample_sequences(task, sequence_count=8, pair_count=60, generator=torch.Generator().manual_seed(0))
    keys = sample.batch.token_ids[:, 0::2] - task.first_token_id
    values = sample.batch.token_ids[:, 1::2] - task.first_token_id - task.key_count
    follows_rule = values == rule_values(task)[keys]

    assert torch.equal(follows_rule, sample.pair_kinds == RULE)
    for sequence_keys, sequence_values, sequence_kinds in zip(keys.tolist(), values.tolist(), sample.pair_kinds.tolist()):
        value_of: dict[int, int] = {}
        for position, (key, value, kind) in enumerate(zip(sequence_keys, sequence_values, sequence_kinds)):
            # A key keeps one value all through a sequence, so a repeat can be recalled.
            assert value_of.setdefault(key, value) == value
            if kind != RULE:
                assert (kind == REPEAT_EXCEPTION) == (key in sequence_keys[:position])
        exception_keys = {key for key, kind in zip(sequence_keys, sequence_kinds) if kind != RULE}
        assert 1 <= len(exception_keys) <= task.exception_count


def test_the_exception_rate_sets_how_many_pairs_break_the_rule(task: OverrideRecallTaskType) -> None:
    generator = torch.Generator().manual_seed(0)
    never_drawn = sample_sequences(OverrideRecallTaskType(key_count=24, value_count=10, exception_count=3, exception_rate=0.0), 20, 50, generator)
    always_drawn = sample_sequences(OverrideRecallTaskType(key_count=24, value_count=10, exception_count=3, exception_rate=1.0), 20, 50, generator)

    # With no pair drawn from the exceptions, they still turn up as 3 of the 24 keys drawn at random.
    assert 0.05 < (never_drawn.pair_kinds != RULE).float().mean() < 0.25
    assert (always_drawn.pair_kinds != RULE).all()
    # Three exception keys over fifty pairs: all but the three first appearances are repeats.
    assert ((always_drawn.pair_kinds == FIRST_EXCEPTION).sum(-1) == 3).all()


def test_the_same_seed_draws_the_same_sequences_and_the_rule_never_changes(task: OverrideRecallTaskType) -> None:
    first = sample_sequences(task, 4, 30, torch.Generator().manual_seed(3))
    again = sample_sequences(task, 4, 30, torch.Generator().manual_seed(3))
    other = sample_sequences(task, 4, 30, torch.Generator().manual_seed(4))

    assert torch.equal(first.batch.token_ids, again.batch.token_ids) and torch.equal(first.pair_kinds, again.pair_kinds)
    assert not torch.equal(first.batch.token_ids, other.batch.token_ids)
    assert torch.equal(rule_values(task), rule_values(task))


def test_training_batches_never_end_and_never_repeat(task: OverrideRecallTaskType) -> None:
    batches = endless_sequences(task, batch_size=3, pair_count=20, generator=torch.Generator().manual_seed(0))

    first, second = next(batches), next(batches)

    assert first.token_ids.shape == (3, 40) and not torch.equal(first.token_ids, second.token_ids)


@pytest.mark.parametrize("broken", [{"first_token_id": 4}, {"value_count": 1}, {"exception_count": 0}, {"exception_count": 600}, {"exception_rate": 1.5}])
def test_an_impossible_task_is_rejected(broken: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        OverrideRecallTaskType(**broken)
