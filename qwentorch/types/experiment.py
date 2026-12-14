"""Types of the surprise-feedback experiment: its task, its settings, and what each run measures. See RESEARCH.md."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, get_args

from torch import Tensor

from qwentorch.types.batch import BatchType

# baseline: the model as it is. error: surprise feedback. label: the same module fed the arriving token without the prediction, the control.
type ExperimentArmType = Literal["baseline", "label", "error"]
# linear: every layer a Gated DeltaNet, so a fixed-size memory is all that reaches back. hybrid: the base config's own layers, with sparse attention.
type ExperimentStackType = Literal["linear", "hybrid"]

# What a key-value pair is to the sequence it sits in, see `OverrideRecallTaskType`. `pair_kinds` holds indices into this.
PAIR_KINDS = ("rule", "first_exception", "repeat_exception")


@dataclass(frozen=True, kw_only=True)
class OverrideRecallTaskType:
    """A synthetic language in which context sometimes contradicts what the weights know.

    A sequence is key-value pairs, a token each. Every key has one value under a rule that never changes, which training
    stores in the weights. Each sequence also picks a few keys as exceptions and gives them other values, which only the
    sequence itself can teach. An exception's first appearance cannot be predicted. Its repeats can, by recalling it.
    """

    key_count: int = 512
    value_count: int = 512
    first_token_id: int = 8  # the ids below it are the model config's control tokens
    exception_count: int = 16  # keys per sequence whose value breaks the rule
    exception_rate: float = 0.3  # share of pairs drawn from the exception keys, the rest from all keys
    world_seed: int = 0  # draws the rule, the same for every run

    def __post_init__(self) -> None:
        if self.first_token_id < 5:
            raise ValueError("first_token_id must leave ids 0 to 4 to the control tokens")
        if self.value_count < 2 or not 1 <= self.exception_count <= self.key_count:
            raise ValueError("an exception needs a second value to take, and exception_count must be in [1, key_count]")
        if not 0 <= self.exception_rate <= 1:
            raise ValueError("exception_rate is a share between 0 and 1")

    @property
    def vocab_size(self) -> int:
        return self.first_token_id + self.key_count + self.value_count


@dataclass(frozen=True, kw_only=True)
class OverrideRecallBatchType:
    batch: BatchType  # token_ids (batch, 2 * pairs): key, value, key, value, ... Every token is a target
    pair_kinds: Tensor  # (batch, pairs): each pair's index into `PAIR_KINDS`


@dataclass(frozen=True, kw_only=True)
class ExperimentConfigType:
    """One experiment's settings: every stack is trained once per seed and arm, on the same sequences from the same starting weights."""

    slug: str = "surprise-feedback"  # names the results directory, see `RunIdentityType`
    arms: tuple[ExperimentArmType, ...] = get_args(ExperimentArmType.__value__)
    stacks: tuple[ExperimentStackType, ...] = get_args(ExperimentStackType.__value__)
    seeds: tuple[int, ...] = (0, 1, 2)
    base_model_config_path: Path = Path("configs/tiny.json")  # the model, before the task's vocabulary and an arm's feedback are set in it
    task: OverrideRecallTaskType = field(default_factory=OverrideRecallTaskType)

    step_count: int = 1000
    batch_size: int = 16
    pair_count: int = 256  # pairs per training sequence, two tokens each
    learning_rate: float = 2e-3
    warmup_step_count: int = 100
    dense_attention_step_count: int = 300  # hybrid stack only, see `TrainingConfigType`

    evaluate_every: int = 250  # steps between the measurements that trace how recall is learned
    evaluation_sequence_count: int = 64  # fresh sequences of the trained length
    long_pair_count: int = 1024  # a second evaluation on longer sequences: more rule pairs between an exception and its repeat
    long_evaluation_sequence_count: int = 16
    evaluation_batch_size: int = 8

    def __post_init__(self) -> None:
        for name, choices in (("arms", get_args(ExperimentArmType.__value__)), ("stacks", get_args(ExperimentStackType.__value__))):
            chosen = getattr(self, name)
            if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(choices):
                raise ValueError(f"{name} must be distinct choices of {', '.join(choices)}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be distinct, and at least one")
        counts = ("step_count", "batch_size", "pair_count", "warmup_step_count", "evaluate_every")
        counts += ("evaluation_sequence_count", "long_pair_count", "long_evaluation_sequence_count", "evaluation_batch_size")
        for name in counts:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        # The final measurement must be of the model as it is served: with sparse attention's budget applied.
        if not 0 <= self.dense_attention_step_count < self.step_count:
            raise ValueError("dense_attention_step_count must be in [0, step_count)")


@dataclass(frozen=True, kw_only=True)
class ExperimentRunType:
    stack: ExperimentStackType
    arm: ExperimentArmType
    seed: int

    @property
    def name(self) -> str:
        return f"{self.stack}-{self.arm}-seed{self.seed}"


@dataclass(frozen=True, kw_only=True)
class RunStartedType:
    """A run of the experiment as it starts."""

    run: ExperimentRunType
    number: int  # counted from 1
    run_count: int
    device: str
    parameter_count: int
    feedback_parameter_count: int  # the share of them that surprise feedback added: 0 for the baseline


@dataclass(frozen=True, kw_only=True)
class RunMeasurementType:
    """What a finished run measured.

    Every evaluation is a mapping from metric name to value. For each kind of pair in `PAIR_KINDS`: `<kind>_loss` (nats),
    `<kind>_accuracy` and `<kind>_count`, all at the position that predicts the pair's value. With a readout,
    `readout_<kind>_accuracy` too. A value is NaN when no pair of its kind was drawn.
    """

    run: ExperimentRunType
    parameter_count: int
    feedback_parameter_count: int
    seconds: float  # training and its measurements, start to end
    tokens_per_second: float  # the median training step's
    evaluations: dict[str, dict[str, float]]  # by evaluation name: trained_length, long, and both again with the feedback withheld (`_silenced`)
    checkpoints: dict[int, dict[str, float]]  # by training step: the trained-length evaluation while training
