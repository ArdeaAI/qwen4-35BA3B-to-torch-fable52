import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor

from qwentorch.api import experiment
from qwentorch.api.experiment import evaluate_override_recall, experiment_model_config, start_experiment
from qwentorch.app import experiment as experiment_app
from qwentorch.data.experiment_store import render_summary
from qwentorch.data.override_recall import rule_values, sample_sequences
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.experiment import (
    ExperimentArmType,
    ExperimentConfigType,
    ExperimentRunType,
    ExperimentStackType,
    OverrideRecallTaskType,
    RunMeasurementType,
    RunStartedType,
)
from qwentorch.types.model_config import Qwen4ConfigType, SurpriseFeedbackConfigType
from qwentorch.types.run import TrainingStepType

SMALL_TASK = OverrideRecallTaskType(key_count=16, value_count=16, exception_count=2)
ARMS: tuple[ExperimentArmType, ...] = ("baseline", "label", "error")


@pytest.fixture
def small_experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, micro_config_json: str) -> ExperimentConfigType:
    """Both stacks and all three arms of the micro model, four steps each, on the CPU in an empty working directory."""
    (tmp_path / "micro.json").write_text(micro_config_json)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(experiment, "best_device", lambda: torch.device("cpu"))
    counts: dict[str, Any] = {"step_count": 4, "batch_size": 2, "pair_count": 8, "warmup_step_count": 1, "dense_attention_step_count": 2, "evaluate_every": 2}
    counts |= {"evaluation_sequence_count": 3, "long_pair_count": 16, "long_evaluation_sequence_count": 2, "evaluation_batch_size": 2}
    return ExperimentConfigType(slug="test-experiment", seeds=(0,), base_model_config_path=tmp_path / "micro.json", task=SMALL_TASK, **counts)


class RuleFollower:
    """Stands in for a model: at every key it is certain of the rule's value, and its readout of the value that really follows."""

    def __init__(self, task: OverrideRecallTaskType) -> None:
        self.task = task
        self.modes: list[str] = []

    # As `nn.Module.eval`: evaluation mode, not Python's `eval`.
    def eval(self) -> None:
        self.modes.append("eval")

    def train(self) -> None:
        self.modes.append("train")

    def forward_with_readout(self, token_ids: Tensor, images: tuple[()], draft_step_count: int) -> tuple[Tensor, None, None, list[Tensor], Tensor]:
        ruled_values = self.task.first_token_id + self.task.key_count + rule_values(self.task)[(token_ids - self.task.first_token_id).clamp(0, self.task.key_count - 1)]
        logits = 50.0 * F.one_hot(ruled_values, self.task.vocab_size)
        return logits, None, None, [], 50.0 * F.one_hot(token_ids[:, 1:], self.task.vocab_size)


@pytest.mark.parametrize("stack", ["linear", "hybrid"])
def test_the_arms_of_a_stack_are_one_model_but_for_the_feedback(micro_config_json: str, stack: ExperimentStackType) -> None:
    baseline, label, error = (Qwen4ConfigType.from_json(experiment_model_config(micro_config_json, SMALL_TASK, stack, arm)).text_config for arm in ARMS)

    assert baseline.surprise_feedback is None and baseline.vocab_size == SMALL_TASK.vocab_size == 40
    # Between the two halves of the four layers.
    assert (label.surprise_feedback, error.surprise_feedback) == (SurpriseFeedbackConfigType(layer_id=3, signal="label"), SurpriseFeedbackConfigType(layer_id=3, signal="error"))
    assert replace(label, surprise_feedback=None) == replace(error, surprise_feedback=None) == baseline
    expected_layers = ("linear_attention",) * 4 if stack == "linear" else ("linear_attention", "linear_attention", "linear_attention", "full_attention")
    assert baseline.layer_types == expected_layers


def test_the_control_tokens_stay_clear_of_the_tasks_symbols(micro_config_json: str) -> None:
    config = Qwen4ConfigType.from_json(experiment_model_config(micro_config_json, SMALL_TASK, "linear", "error"))
    control_tokens = {config.text_config.bos_token_id, config.text_config.eos_token_id, config.image_token_id, config.video_token_id}
    control_tokens |= {config.vision_start_token_id, config.vision_end_token_id}

    assert max(control_tokens) < SMALL_TASK.first_token_id


def test_evaluation_scores_each_kind_of_pair_at_its_keys_position() -> None:
    batches = [sample_sequences(SMALL_TASK, 3, 30, torch.Generator().manual_seed(seed)) for seed in (0, 1)]
    model = RuleFollower(SMALL_TASK)

    metrics = evaluate_override_recall(cast(ConditionalGenerationModel, model), batches, torch.device("cpu"))

    kinds = torch.cat([batch.pair_kinds.flatten() for batch in batches])
    assert [metrics[f"{kind}_count"] for kind in ("rule", "first_exception", "repeat_exception")] == [int((kinds == index).sum()) for index in range(3)]
    assert sum(metrics[f"{kind}_count"] for kind in ("rule", "first_exception", "repeat_exception")) == 180
    # Certain of the rule: right at every pair that follows it, and wrong by the whole margin at every exception.
    assert (metrics["rule_accuracy"], metrics["first_exception_accuracy"], metrics["repeat_exception_accuracy"]) == (1.0, 0.0, 0.0)
    assert metrics["rule_loss"] < 1e-6 and metrics["first_exception_loss"] == pytest.approx(50.0) and metrics["repeat_exception_loss"] == pytest.approx(50.0)
    assert (metrics["readout_rule_accuracy"], metrics["readout_first_exception_accuracy"], metrics["readout_repeat_exception_accuracy"]) == (1.0, 1.0, 1.0)
    assert model.modes == ["eval", "train"]


def test_an_experiment_leaves_its_settings_every_runs_measurements_and_a_summary(small_experiment: ExperimentConfigType) -> None:
    results_directory, events = start_experiment(small_experiment)
    events = list(events)

    started = [event for event in events if isinstance(event, RunStartedType)]
    measurements = [event for event in events if isinstance(event, RunMeasurementType)]
    names = ["linear-baseline-seed0", "linear-label-seed0", "linear-error-seed0", "hybrid-baseline-seed0", "hybrid-label-seed0", "hybrid-error-seed0"]
    assert re.fullmatch(r"results/\d{8}_\d{6}-test-experiment", str(results_directory))
    assert [event.run.name for event in started] == [measurement.run.name for measurement in measurements] == names
    assert [type(event) for event in events[:6]] == [RunStartedType, *[TrainingStepType] * 4, RunMeasurementType]
    assert sorted(path.name for path in results_directory.iterdir()) == ["experiment_config.json", "measurements.jsonl", "runs", "summary.md"]
    assert sorted(path.name for path in (results_directory / "runs").iterdir()) == sorted(names)
    for name in names:
        run_directory = results_directory / "runs" / name
        assert [json.loads(line)["step"] for line in (run_directory / "steps.jsonl").read_text().splitlines()] == [1, 2, 3, 4]
        Qwen4ConfigType.from_json((run_directory / "model_config.json").read_text())
    # The runs are measured, not served: no weights are saved where `uv run prompt` would find them.
    assert not Path("models").exists()

    saved = [json.loads(line) for line in (results_directory / "measurements.jsonl").read_text().splitlines()]
    assert [line["run"] for line in saved] == [{"stack": name.split("-")[0], "arm": name.split("-")[1], "seed": 0} for name in names]
    assert json.loads((results_directory / "experiment_config.json").read_text())["task"]["exception_count"] == 2
    for measurement in measurements:
        assert measurement.evaluations.keys() == {"trained_length", "long", "trained_length_silenced", "long_silenced"}
        assert measurement.checkpoints.keys() == {2}
        counted = measurement.evaluations["trained_length"]
        assert counted["rule_count"] + counted["first_exception_count"] + counted["repeat_exception_count"] == 3 * 8
        assert ("readout_rule_accuracy" in counted) == (measurement.run.arm != "baseline")
        if measurement.run.arm == "baseline":
            # A model without feedback has none to withhold.
            assert measurement.evaluations["trained_length_silenced"] == pytest.approx(counted, nan_ok=True)
    summary = (results_directory / "summary.md").read_text()
    assert "6 of 6 runs finished" in summary and "## linear stack" in summary and "## hybrid stack" in summary and "error - label" in summary


def test_the_arms_of_a_seed_start_from_the_same_weights_and_read_the_same_sequences(small_experiment: ExperimentConfigType) -> None:
    results_directory, events = start_experiment(replace(small_experiment, stacks=("linear",)))
    events = list(events)

    baseline, label, error = (event for event in events if isinstance(event, RunMeasurementType))
    first_steps = ((results_directory / "runs" / f"linear-{arm}-seed0" / "steps.jsonl").read_text().splitlines()[0] for arm in ARMS)
    first_losses = [json.loads(first_step)["next_token_loss"] for first_step in first_steps]
    # The feedback starts at zero, so before the first update the three arms are one function of one batch.
    assert first_losses == pytest.approx([first_losses[0]] * 3, rel=1e-5)
    assert baseline.feedback_parameter_count == 0 and label.feedback_parameter_count == error.feedback_parameter_count == 8 * 64 * 64 + 8 * 64
    assert label.parameter_count == error.parameter_count == baseline.parameter_count + error.feedback_parameter_count


def test_an_experiment_cut_short_leaves_a_summary_of_the_finished_runs(small_experiment: ExperimentConfigType) -> None:
    results_directory, events = start_experiment(replace(small_experiment, stacks=("linear",)))
    for event in events:
        if isinstance(event, RunMeasurementType):
            break
    events.close()

    assert "1 of 3 runs finished" in (results_directory / "summary.md").read_text()
    assert len((results_directory / "measurements.jsonl").read_text().splitlines()) == 1


def test_a_bad_slug_or_base_config_fails_before_anything_is_written(small_experiment: ExperimentConfigType) -> None:
    with pytest.raises(ValueError, match="slug"):
        start_experiment(replace(small_experiment, slug="Not A Slug"))
    with pytest.raises(FileNotFoundError):
        start_experiment(replace(small_experiment, base_model_config_path=Path("missing.json")))

    assert not Path("results").exists()


@pytest.mark.parametrize("broken", [{"arms": ()}, {"arms": ("error", "error")}, {"stacks": ("dense",)}, {"seeds": ()}, {"step_count": 0}, {"dense_attention_step_count": 1000}])
def test_an_invalid_experiment_setting_is_rejected(broken: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        ExperimentConfigType(**broken)


def measurement(arm: ExperimentArmType, seed: int, repeat_loss: float) -> RunMeasurementType:
    evaluation = {"repeat_exception_loss": repeat_loss, "repeat_exception_accuracy": 0.5, "rule_accuracy": 1.0, "first_exception_accuracy": 0.0}
    run = ExperimentRunType(stack="linear", arm=arm, seed=seed)
    evaluations = {"trained_length": evaluation, "long": evaluation, "trained_length_silenced": evaluation, "long_silenced": evaluation}
    counts = {"parameter_count": 1000, "feedback_parameter_count": 0}
    return RunMeasurementType(run=run, **counts, seconds=120.0, tokens_per_second=5000.0, evaluations=evaluations, checkpoints={250: evaluation})


def test_the_summary_pairs_arms_by_seed() -> None:
    config = ExperimentConfigType(stacks=("linear",), seeds=(0, 1))
    measurements = [measurement("baseline", 0, 3.0), measurement("label", 0, 2.0), measurement("error", 0, 1.5)]
    measurements += [measurement("baseline", 1, 4.0), measurement("label", 1, 2.5), measurement("error", 1, 2.0)]

    summary = render_summary(config, measurements)

    assert "6 of 6 runs finished" in summary
    # Error against label: 1.5 - 2.0 and 2.0 - 2.5, the same gap on both seeds.
    assert "-0.500 ± 0.000 (2 of 2 seeds below zero)" in summary
    # Error against baseline: -1.5 and -2.0. Label against baseline: -1.0 and -1.5.
    assert "-1.750 ± 0.354 (2 of 2 seeds below zero)" in summary and "-1.250 ± 0.354 (2 of 2 seeds below zero)" in summary
    assert "| 250 | 3.500 ± 0.707 | 2.250 ± 0.354 | 1.750 ± 0.354 |" in summary


def test_a_summary_of_an_unfinished_seed_compares_only_what_both_arms_finished() -> None:
    config = ExperimentConfigType(stacks=("linear",), seeds=(0, 1))

    summary = render_summary(config, [measurement("baseline", 0, 3.0), measurement("label", 0, 2.0), measurement("error", 0, 1.5), measurement("baseline", 1, 4.0)])

    assert "4 of 6 runs finished" in summary and "-0.500 (1 of 1 seeds below zero)" in summary


def test_flags_become_a_typed_experiment_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    received = []

    def fake_start_experiment(config: ExperimentConfigType) -> tuple[Path, object]:
        received.append(config)
        (tmp_path / "summary.md").write_text("# nothing ran")
        return tmp_path, (event for event in ())

    monkeypatch.setattr(experiment_app, "start_experiment", fake_start_experiment)
    flags = ["--stacks", "linear", "--seeds", "3", "4", "--arms", "label", "error", "--step-count", "7", "--dense-attention-step-count", "2", "--exception-count", "5"]
    monkeypatch.setattr(sys, "argv", ["experiment", *flags])

    experiment_app.main()

    task = OverrideRecallTaskType(exception_count=5)
    assert received == [ExperimentConfigType(stacks=("linear",), seeds=(3, 4), arms=("label", "error"), step_count=7, dense_attention_step_count=2, task=task)]


def test_an_invalid_flag_exits_with_a_usage_error(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["experiment", "--step-count", "200"])

    with pytest.raises(SystemExit) as exit_info:
        experiment_app.main()

    assert exit_info.value.code == 2
    assert "dense_attention_step_count must be in [0, step_count)" in capsys.readouterr().err
