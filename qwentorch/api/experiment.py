"""Use-case: run the surprise-feedback experiment and yield its events. See RESEARCH.md."""

import json
import statistics
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

from qwentorch.api.device import best_device
from qwentorch.data.experiment_store import ExperimentStore
from qwentorch.data.override_recall import endless_sequences, sample_sequences
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.model.surprise_feedback import SurpriseFeedback
from qwentorch.training.loop import train
from qwentorch.types.experiment import (
    PAIR_KINDS,
    ExperimentArmType,
    ExperimentConfigType,
    ExperimentRunType,
    ExperimentStackType,
    OverrideRecallBatchType,
    OverrideRecallTaskType,
    RunMeasurementType,
    RunStartedType,
)
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.run import RunIdentityType, TrainingStepType
from qwentorch.types.training_config import TrainingConfigType

type ExperimentEventType = RunStartedType | TrainingStepType | RunMeasurementType

# Evaluation sequences are drawn from their own seed: the same for every run, and never a training seed's.
_EVALUATION_SEED = 20_261_214


def experiment_model_config(base_model_config_json: str, task: OverrideRecallTaskType, stack: ExperimentStackType, arm: ExperimentArmType) -> str:
    """Derives the model one run trains from the base config. The arms of a stack differ in nothing but `surprise_feedback`.

    Args:
        base_model_config_json: A model config file's text, such as `configs/tiny.json`.
        task: Sets the vocabulary: the task's symbols and the control tokens below them.
        stack: `linear` makes every layer a Gated DeltaNet, `hybrid` keeps the base config's layers.
        arm: `baseline` adds nothing. The others add surprise feedback between the two halves of the stack, with the arm as its signal.
    """
    raw = json.loads(base_model_config_json)
    text = raw["text_config"]
    layer_count = text["num_hidden_layers"]
    # The model never meets a control token here. They only need ids inside the vocabulary and away from the task's symbols.
    text |= {"vocab_size": task.vocab_size, "bos_token_id": 0, "eos_token_id": 0}
    raw |= {"image_token_id": 1, "video_token_id": 2, "vision_start_token_id": 3, "vision_end_token_id": 4}
    if stack == "linear":
        text["layer_types"] = ["linear_attention"] * layer_count
    if arm != "baseline":
        text["surprise_feedback"] = {"layer_id": layer_count // 2 + 1, "signal": arm}
    return json.dumps(raw, indent=2)


@contextmanager
def _feedback_withheld(model: ConditionalGenerationModel) -> Generator[None]:
    modules = [module for module in model.modules() if isinstance(module, SurpriseFeedback)]
    for module in modules:
        module.is_silenced = True
    try:
        yield
    finally:
        for module in modules:
            module.is_silenced = False


@torch.no_grad()
def evaluate_override_recall(model: ConditionalGenerationModel, batches: Sequence[OverrideRecallBatchType], device: torch.device) -> dict[str, float]:
    """Measures how well the model predicts each pair's value, apart for each kind of pair.

    Args:
        model: Already on `device`. It is left in training mode.
        batches: Sequences of the override-recall task.
        device: Where batches are moved to.

    Returns:
        The metrics of one evaluation, see `RunMeasurementType`.
    """
    model.eval()
    losses, is_correct, readout_is_correct, kinds = [], [], [], []
    for sample in batches:
        token_ids = sample.batch.token_ids.to(device)
        logits, _, _, _, readout_logits = model.forward_with_readout(token_ids, (), draft_step_count=0)
        # Keys sit at the even positions and each value follows its key, so a value is predicted at its key's position.
        values, value_logits = token_ids[:, 1::2], logits[:, 0::2].float()
        losses.append(F.cross_entropy(value_logits.flatten(0, 1), values.flatten(), reduction="none").cpu())
        is_correct.append((value_logits.argmax(-1) == values).flatten().cpu())
        if readout_logits is not None:
            readout_is_correct.append((readout_logits[:, 0::2].argmax(-1) == values).flatten().cpu())
        kinds.append(sample.pair_kinds.flatten())
    model.train()

    all_kinds = torch.cat(kinds)
    per_pair = {"{kind}_loss": torch.cat(losses), "{kind}_accuracy": torch.cat(is_correct).float()}
    if readout_is_correct:
        per_pair["readout_{kind}_accuracy"] = torch.cat(readout_is_correct).float()
    metrics: dict[str, float] = {}
    for kind_index, kind in enumerate(PAIR_KINDS):
        of_kind = all_kinds == kind_index
        metrics[f"{kind}_count"] = float(of_kind.sum())
        metrics |= {name.format(kind=kind): values[of_kind].mean().item() for name, values in per_pair.items()}
    return metrics


def _evaluation_batches(task: OverrideRecallTaskType, sequence_count: int, pair_count: int, batch_size: int, generator: torch.Generator) -> list[OverrideRecallBatchType]:
    sizes = [min(batch_size, sequence_count - first) for first in range(0, sequence_count, batch_size)]
    return [sample_sequences(task, size, pair_count, generator) for size in sizes]


def _runs(config: ExperimentConfigType, base_model_config_json: str, store: ExperimentStore) -> Generator[ExperimentEventType]:
    device = best_device()
    task = config.task
    evaluation_generator = torch.Generator().manual_seed(_EVALUATION_SEED)
    trained_length = _evaluation_batches(task, config.evaluation_sequence_count, config.pair_count, config.evaluation_batch_size, evaluation_generator)
    long = _evaluation_batches(task, config.long_evaluation_sequence_count, config.long_pair_count, config.evaluation_batch_size, evaluation_generator)
    # A seed's arms run back to back, so an experiment cut short leaves whole comparisons.
    runs = [ExperimentRunType(stack=stack, arm=arm, seed=seed) for stack in config.stacks for seed in config.seeds for arm in config.arms]
    measurements: list[RunMeasurementType] = []
    for number, run in enumerate(runs, start=1):
        model_config_json = experiment_model_config(base_model_config_json, task, run.stack, run.arm)
        model_config = Qwen4ConfigType.from_json(model_config_json)
        # The seed draws the weights, and through a generator of its own the training sequences. Surprise feedback draws nothing,
        # so the arms of a seed start from the same weights and read the same sequences in the same order.
        torch.manual_seed(run.seed)
        model = ConditionalGenerationModel(model_config).to(device)
        batches = endless_sequences(task, config.batch_size, config.pair_count, torch.Generator().manual_seed(run.seed))
        training_config = TrainingConfigType(
            seed=run.seed,
            step_count=config.step_count,
            batch_size=config.batch_size,
            sequence_length=2 * config.pair_count,
            learning_rate=config.learning_rate,
            warmup_step_count=config.warmup_step_count,
            dense_attention_step_count=config.dense_attention_step_count,
            draft_step_count=0,  # the multi-token prediction head is no part of the question, and stays untrained
            validate_every=config.step_count,
        )
        counts = {"parameter_count": sum(parameter.numel() for parameter in model.parameters())}
        counts["feedback_parameter_count"] = sum(parameter.numel() for module in model.modules() if isinstance(module, SurpriseFeedback) for parameter in module.parameters())
        store.start_run(run, model_config_json)
        yield RunStartedType(run=run, number=number, run_count=len(runs), device=device.type, **counts)

        started = time.perf_counter()
        speeds: list[float] = []
        checkpoints: dict[int, dict[str, float]] = {}
        for step in train(model, model_config.text_config, batches, [sample.batch for sample in trained_length[:1]], training_config, device):
            store.record_step(run, step)
            speeds.append(step.tokens_per_second)
            if step.step % config.evaluate_every == 0 and step.step < config.step_count:
                checkpoints[step.step] = evaluate_override_recall(model, trained_length, device)
            yield step

        evaluations = {"trained_length": evaluate_override_recall(model, trained_length, device), "long": evaluate_override_recall(model, long, device)}
        with _feedback_withheld(model):
            evaluations |= {"trained_length_silenced": evaluate_override_recall(model, trained_length, device), "long_silenced": evaluate_override_recall(model, long, device)}
        seconds = time.perf_counter() - started
        measurement = RunMeasurementType(run=run, **counts, seconds=seconds, tokens_per_second=statistics.median(speeds), evaluations=evaluations, checkpoints=checkpoints)
        store.record_measurement(measurement)
        measurements.append(measurement)
        store.write_summary(config, measurements)
        yield measurement
        del model
        if device.type == "mps":
            torch.mps.empty_cache()


def start_experiment(config: ExperimentConfigType) -> tuple[Path, Generator[ExperimentEventType]]:
    """Prepares the experiment's directory and its runs.

    Args:
        config: Which stacks, arms and seeds to train, on how much data, for how long.

    Returns:
        The results directory, and the experiment's events. The runs train as the events are read: each run starts with a
        `RunStartedType`, yields its training steps, and ends with its `RunMeasurementType`. After every run the directory's
        `summary.md` is rewritten, so closing the events early leaves the finished runs summarized.

    Raises:
        ValueError: The slug or the base model config does not work.
        FileNotFoundError: The base model config is missing.
    """
    # First, so a bad slug or config fails before anything is written.
    identity = RunIdentityType(started_at=datetime.now(), slug=config.slug)
    base_model_config_json = config.base_model_config_path.read_text()
    for stack in config.stacks:
        for arm in config.arms:
            Qwen4ConfigType.from_json(experiment_model_config(base_model_config_json, config.task, stack, arm))
    store = ExperimentStore(identity)
    store.save_config(config)
    store.write_summary(config, [])
    return store.directory, _runs(config, base_model_config_json, store)
