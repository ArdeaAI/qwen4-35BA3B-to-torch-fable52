"""Experiment persistence: settings, every run's steps and measurements, and a readable summary under `./results`."""

import json
import statistics
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

from qwentorch.data.run_store import RESULTS_DIRECTORY
from qwentorch.types.experiment import ExperimentArmType, ExperimentConfigType, ExperimentRunType, ExperimentStackType, RunMeasurementType
from qwentorch.types.run import RunIdentityType, TrainingStepType

PRIMARY_METRIC = "repeat_exception_loss"
# The comparisons that carry the argument, each as (arm, the arm it is measured against).
_CONTRASTS: tuple[tuple[ExperimentArmType, ExperimentArmType], ...] = (("error", "label"), ("error", "baseline"), ("label", "baseline"))

_READING = """## How to read this

The primary metric is the loss on repeats of an exception, on the linear stack, at the trained length.
Each difference is paired by seed: both arms started from the same weights and read the same sequences.

- **Supports the hypothesis:** `error - label` is below zero on every seed, grows on the long evaluation, and withholding the feedback raises the error arm's loss.
- **Weakens it:** `error - label` is within the spread across seeds while both beat the baseline. The extra input helps, the error in it does not.
- **Rules it out:** `error - label` is zero or above on both evaluations, in a run that passes the checks below.
- **Says nothing:** every arm's repeat accuracy is near 0 or near 1 on both evaluations, or the readout's rule accuracy is low.
  A readout that cannot predict the rule sends an error for every pair, which is the label arm's signal under another name.
- **Signals a bug:** any arm's first-exception accuracy is well above chance. Nothing before an exception's first appearance says what its value is.

With three seeds this is a screen, not a test: read the per-seed signs, not a p-value.
"""


def _mean_and_spread(values: Sequence[float]) -> str:
    if not values:
        return "n/a"
    return f"{statistics.fmean(values):.3f}" + (f" ± {statistics.stdev(values):.3f}" if len(values) > 1 else "")


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [" | ".join(header), " | ".join("---" for _ in header), *(" | ".join(row) for row in rows)]
    return "".join(f"| {line} |\n" for line in lines)


def _stack_summary(config: ExperimentConfigType, stack: ExperimentStackType, measurements: Sequence[RunMeasurementType]) -> str:
    # Per arm, its finished runs by seed.
    by_arm = {arm: {measurement.run.seed: measurement for measurement in measurements if measurement.run.arm == arm} for arm in config.arms}
    contrasts = [(arm, reference) for arm, reference in _CONTRASTS if by_arm.get(arm) and by_arm.get(reference)]

    def by_seed(arm: ExperimentArmType, evaluation: str, metric: str) -> dict[int, float]:
        return {seed: measurement.evaluations[evaluation][metric] for seed, measurement in by_arm[arm].items() if metric in measurement.evaluations.get(evaluation, {})}

    def cell(arm: ExperimentArmType, evaluation: str, metric: str) -> str:
        return _mean_and_spread(list(by_seed(arm, evaluation, metric).values()))

    def paired_difference(arm: ExperimentArmType, reference: ExperimentArmType, evaluation: str) -> str:
        ours, theirs = by_seed(arm, evaluation, PRIMARY_METRIC), by_seed(reference, evaluation, PRIMARY_METRIC)
        differences = [ours[seed] - theirs[seed] for seed in sorted(ours.keys() & theirs.keys())]
        below_zero = sum(difference < 0 for difference in differences)
        return f"{_mean_and_spread(differences)} ({below_zero} of {len(differences)} seeds below zero)" if differences else "n/a"

    primary_header = ["evaluation", *config.arms, *(f"{arm} - {reference}" for arm, reference in contrasts)]
    primary_rows = []
    for evaluation, label in (("trained_length", f"trained length, {config.pair_count} pairs"), ("long", f"long, {config.long_pair_count} pairs")):
        differences = [paired_difference(arm, reference, evaluation) for arm, reference in contrasts]
        primary_rows.append([label, *(cell(arm, evaluation, PRIMARY_METRIC) for arm in config.arms), *differences])

    check_header = ["arm", "runs", "rule accuracy", "first-exception accuracy", "repeat accuracy", "repeat accuracy, long"]
    check_header += ["repeat loss, feedback withheld", "readout rule accuracy"]
    check_rows = []
    for arm in config.arms:
        accuracies = [cell(arm, "trained_length", f"{kind}_accuracy") for kind in ("rule", "first_exception", "repeat_exception")]
        withheld, readout = cell(arm, "trained_length_silenced", PRIMARY_METRIC), cell(arm, "trained_length", "readout_rule_accuracy")
        check_rows.append([arm, str(len(by_arm[arm])), *accuracies, cell(arm, "long", "repeat_exception_accuracy"), withheld, readout])

    cost_header = ["arm", "parameters", "of them surprise feedback", "tokens per second", "minutes per run"]
    cost_rows = []
    for arm in config.arms:
        if runs := list(by_arm[arm].values()):
            speeds, minutes = [run.tokens_per_second for run in runs], [run.seconds / 60 for run in runs]
            cost_rows.append([arm, f"{runs[0].parameter_count:,}", f"{runs[0].feedback_parameter_count:,}", _mean_and_spread(speeds), _mean_and_spread(minutes)])

    curve_rows = []
    for step in sorted({step for arm in config.arms for measurement in by_arm[arm].values() for step in measurement.checkpoints}):
        at_step = ([measurement.checkpoints[step][PRIMARY_METRIC] for measurement in by_arm[arm].values() if step in measurement.checkpoints] for arm in config.arms)
        curve_rows.append([str(step), *(_mean_and_spread(values) for values in at_step)])

    sections = [f"## {stack} stack\n", "Loss on repeats of an exception, in nats, lower is better. Mean ± standard deviation across seeds.\n", _table(primary_header, primary_rows)]
    sections += ["Checks, at the trained length unless named. Accuracies are shares of pairs.\n", _table(check_header, check_rows)]
    sections += ["Cost.\n", _table(cost_header, cost_rows)]
    if curve_rows:
        # While sparse attention's budget is lifted, the hybrid stack is measured as it trains: with dense attention.
        dense_note = f" Dense attention through step {config.dense_attention_step_count}." if stack == "hybrid" and config.dense_attention_step_count else ""
        sections += [f"Loss on repeats of an exception while training, at the trained length.{dense_note}\n", _table(["step", *config.arms], curve_rows)]
    return "\n".join(sections)


def render_summary(config: ExperimentConfigType, measurements: Sequence[RunMeasurementType]) -> str:
    """The experiment so far as Markdown: per stack, the primary metric by arm with paired differences, the checks that make it readable, and the cost.

    Args:
        config: The experiment's settings.
        measurements: The runs finished so far, in any order.
    """
    run_count = len(config.stacks) * len(config.seeds) * len(config.arms)
    task = config.task
    lines = [
        "# Surprise feedback on override recall\n",
        f"{len(measurements)} of {run_count} runs finished. Seeds {', '.join(map(str, config.seeds))}.",
        f"Each run trains {config.step_count} steps of {config.batch_size} sequences, {config.pair_count} pairs each.",
        f"Per sequence, {task.exception_count} of {task.key_count} keys are exceptions, and {task.exception_rate:.0%} of pairs are drawn from them.",
        "The hypothesis, the arms and the decision rule are in RESEARCH.md.\n",
    ]
    stacks = [_stack_summary(config, stack, [measurement for measurement in measurements if measurement.run.stack == stack]) for stack in config.stacks]
    return "\n".join([*lines, *stacks, _READING])


class ExperimentStore:
    """One experiment's files, all under `results/<experiment name>`. No weights are kept: the runs are measured, not served."""

    def __init__(self, identity: RunIdentityType, results_directory: Path = RESULTS_DIRECTORY) -> None:
        self.directory = results_directory / identity.name
        # Must be new: two experiments never write into the same directory.
        self.directory.mkdir(parents=True)

    def _run_directory(self, run: ExperimentRunType) -> Path:
        return self.directory / "runs" / run.name

    def save_config(self, config: ExperimentConfigType) -> None:
        (self.directory / "experiment_config.json").write_text(json.dumps(asdict(config), indent=2, default=str))

    def start_run(self, run: ExperimentRunType, model_config_json: str) -> None:
        """Makes the run's directory and keeps the exact model it trains."""
        self._run_directory(run).mkdir(parents=True)
        (self._run_directory(run) / "model_config.json").write_text(model_config_json)

    def record_step(self, run: ExperimentRunType, step: TrainingStepType) -> None:
        with (self._run_directory(run) / "steps.jsonl").open("a") as steps_file:
            steps_file.write(json.dumps(asdict(step)) + "\n")

    def record_measurement(self, measurement: RunMeasurementType) -> None:
        with (self.directory / "measurements.jsonl").open("a") as measurements_file:
            measurements_file.write(json.dumps(asdict(measurement)) + "\n")

    def write_summary(self, config: ExperimentConfigType, measurements: Sequence[RunMeasurementType]) -> Path:
        """Rewrites `summary.md` from the runs finished so far, so an experiment cut short still leaves a readable result."""
        path = self.directory / "summary.md"
        path.write_text(render_summary(config, measurements))
        return path
