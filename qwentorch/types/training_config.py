"""Training configuration types."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self, get_args

type TrainingStageType = Literal["pretrain", "posttrain"]


@dataclass(frozen=True, kw_only=True)
class TrainingConfigType:
    """One run's settings. The field defaults are pre-training's, see `for_stage`."""

    stage: TrainingStageType = "pretrain"  # pretrain: raw documents, from random weights. posttrain: conversations, from a run's weights
    starting_run: str | None = None  # post-training only: a directory name under models/. Omitted, the latest pre-trained run
    slug: str = "pretrain"  # names the run, see `RunIdentityType`
    model_config_path: Path = Path("configs/tiny.json")  # post-training rebuilds its starting run's model instead
    seed: int = 0

    step_count: int = 1500
    batch_size: int = 8  # text sequences per step
    sequence_length: int = 256  # tokens per text sequence; a longer conversation is cut to it
    caption_batch_every: int = 4  # every this many steps, the batch is images with their text instead of text alone
    caption_batch_size: int = 32
    min_image_pixels: int = 32 * 32  # images are resized to between these pixel counts
    max_image_pixels: int = 128 * 128

    learning_rate: float = 2e-3  # the peak, reached at the end of the warm-up
    warmup_step_count: int = 100
    weight_decay: float = 0.1
    gradient_clip_norm: float = 1.0
    dense_attention_step_count: int = 500  # steps before sparse attention's budget applies
    draft_step_count: int = 2  # tokens past the next one that the multi-token prediction head learns to draft at every position. 0 leaves it untrained
    draft_loss_weight: float = 0.3  # the drafts' weight in the objective, where the next token's is 1

    validate_every: int = 100
    validation_batch_count: int = 4
    snapshot_every: int = 500

    tiny_stories_megabytes: int = 50
    shapes_image_count: int = 5000

    def __post_init__(self) -> None:
        if self.stage not in get_args(TrainingStageType.__value__):
            raise ValueError(f"unsupported stage {self.stage!r}")
        if self.starting_run is not None and self.stage == "pretrain":
            raise ValueError("pre-training starts from random weights: a starting_run needs the posttrain stage")
        counts = ("step_count", "batch_size", "sequence_length", "caption_batch_every", "caption_batch_size", "min_image_pixels", "warmup_step_count")
        counts += ("validate_every", "validation_batch_count", "snapshot_every", "tiny_stories_megabytes", "shapes_image_count")
        for name in counts:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.max_image_pixels < self.min_image_pixels:
            raise ValueError("max_image_pixels must be at least min_image_pixels")
        if self.learning_rate <= 0 or self.gradient_clip_norm <= 0:
            raise ValueError("learning_rate and gradient_clip_norm must be positive")
        for name in ("weight_decay", "dense_attention_step_count", "draft_step_count", "draft_loss_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")

    @classmethod
    def for_stage(cls, stage: TrainingStageType) -> Self:
        """A stage's default settings.

        Post-training starts from trained weights, so it moves them less and for fewer steps.
        Its attention is sparse from the first step: the indexers have already learned what to select.
        Every other batch is images, since answering a question about one takes the most learning.
        """
        if stage == "pretrain":
            return cls()
        return cls(stage=stage, slug="posttrain", step_count=1000, caption_batch_every=2, learning_rate=5e-4, warmup_step_count=50, dense_attention_step_count=0)
