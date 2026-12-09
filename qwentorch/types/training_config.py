"""Training configuration types."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, kw_only=True)
class TrainingConfigType:
    slug: str = "pretrain"  # names the run, see `RunIdentityType`
    model_config_path: Path = Path("configs/tiny.json")
    seed: int = 0

    step_count: int = 1500
    batch_size: int = 8  # text sequences per step
    sequence_length: int = 256  # tokens per text sequence
    caption_batch_every: int = 4  # every this many steps, the batch is captioned images instead of text
    caption_batch_size: int = 32
    min_image_pixels: int = 32 * 32  # images are resized to between these pixel counts
    max_image_pixels: int = 128 * 128

    learning_rate: float = 2e-3  # the peak, reached at the end of the warm-up
    warmup_step_count: int = 100
    weight_decay: float = 0.1
    gradient_clip_norm: float = 1.0
    dense_attention_step_count: int = 500  # steps before sparse attention's budget applies

    validate_every: int = 100
    validation_batch_count: int = 4
    snapshot_every: int = 500

    tiny_stories_megabytes: int = 50
    shapes_image_count: int = 5000

    def __post_init__(self) -> None:
        counts = ("step_count", "batch_size", "sequence_length", "caption_batch_every", "caption_batch_size", "min_image_pixels", "warmup_step_count")
        counts += ("validate_every", "validation_batch_count", "snapshot_every", "tiny_stories_megabytes", "shapes_image_count")
        for name in counts:
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.max_image_pixels < self.min_image_pixels:
            raise ValueError("max_image_pixels must be at least min_image_pixels")
        if self.learning_rate <= 0 or self.gradient_clip_norm <= 0:
            raise ValueError("learning_rate and gradient_clip_norm must be positive")
        if self.weight_decay < 0 or self.dense_attention_step_count < 0:
            raise ValueError("weight_decay and dense_attention_step_count cannot be negative")
