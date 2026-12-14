"""Run identity and training event types."""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from qwentorch.types.training_config import TrainingConfigType


@dataclass(frozen=True, kw_only=True)
class RunIdentityType:
    started_at: datetime
    slug: str

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", self.slug):
            raise ValueError(f"a run slug is lowercase words joined by hyphens, got {self.slug!r}")

    @property
    def name(self) -> str:
        """What the run's directories are called: `YYYYMMDD_HHMMSS-slug`."""
        return f"{self.started_at:%Y%m%d_%H%M%S}-{self.slug}"


@dataclass(frozen=True, kw_only=True)
class TrainingRunType:
    """A training run as it starts: what trains, on what, and where its files go."""

    identity: RunIdentityType
    device: str
    parameter_count: int
    snapshots_directory: Path
    results_directory: Path


@dataclass(frozen=True, kw_only=True)
class StoredRunType:
    """A past run, as its files are found on disk."""

    name: str
    model_config_path: Path
    snapshot_paths: tuple[Path, ...]  # earliest step first, never empty
    results_directory: Path
    training_config: TrainingConfigType


@dataclass(frozen=True, kw_only=True)
class TrainingStepType:
    """One optimizer step's measurements."""

    step: int  # counted from 1
    next_token_loss: float
    load_balancing_loss: float
    indexer_loss: float
    learning_rate: float
    tokens_per_second: float
    image_count: int  # images in the step's batch: 0 for a text batch
    attention_is_dense: bool  # whether sparse attention's budget was lifted
    validation_loss: float | None = None  # next-token loss on held-out text, on the steps that measure it
    draft_loss: float | None = None  # the multi-token prediction head's loss, on a run that drafts
    readout_loss: float | None = None  # the surprise readout's next-token loss, on a model with surprise feedback
