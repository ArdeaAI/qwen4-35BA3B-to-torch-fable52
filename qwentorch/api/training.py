"""Use-case: run a training job and yield its events."""

from collections.abc import Generator, Iterator
from datetime import datetime
from itertools import count

import torch
from torch.utils.data import DataLoader

from qwentorch.data.datasets import ImageCaptionDataset, TextWindowDataset, collate, endless_batches, prepare_shapes, prepare_tiny_stories
from qwentorch.data.plots import render_training_figure
from qwentorch.data.run_store import RunStore
from qwentorch.data.tokenizer import SampleEncoder, load_tokenizer
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.training.loop import train
from qwentorch.types.batch import BatchType
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.run import RunIdentityType, TrainingRunType, TrainingStepType
from qwentorch.types.training_config import TrainingConfigType


def _best_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _interleaved(text_batches: Iterator[BatchType], caption_batches: Iterator[BatchType], caption_batch_every: int) -> Iterator[BatchType]:
    for step in count(1):
        yield next(caption_batches if step % caption_batch_every == 0 else text_batches)


def _persisted(steps: Iterator[TrainingStepType], model: ConditionalGenerationModel, store: RunStore, config: TrainingConfigType) -> Generator[TrainingStepType]:
    """Passes the steps along, writing each to the run's files."""
    last_step = 0
    try:
        for step in steps:
            store.record(step)
            last_step = step.step
            if step.step % config.snapshot_every == 0 and step.step < config.step_count:
                store.save_snapshot(model, step.step)
            yield step
    finally:
        # However the run ends, finished or cut short, it leaves its latest weights and its figure behind.
        if last_step:
            store.save_snapshot(model, last_step)
            render_training_figure(store.steps(), store.results_directory / "training.png")


def start_training(config: TrainingConfigType) -> tuple[TrainingRunType, Generator[TrainingStepType]]:
    """Prepares the data, the model and the run's directories.

    Args:
        config: What to train, on how much data, for how long.

    Returns:
        The run, and its steps. The steps train as they are read: each one read is one optimizer step taken,
        recorded under `results/<run>`, with snapshots under `models/<run>`. Closing them early ends the run cleanly.

    Raises:
        ValueError: The slug, the model config, or the amount of data does not work.
    """
    # First, so a bad slug fails before any download.
    identity = RunIdentityType(started_at=datetime.now(), slug=config.slug)
    torch.manual_seed(config.seed)
    shuffling = torch.Generator().manual_seed(config.seed)
    device = _best_device()
    model_config_json = config.model_config_path.read_text()
    model_config = Qwen4ConfigType.from_json(model_config_json)

    tokenizer = load_tokenizer()
    padding = tokenizer.end_of_text_id
    stories = prepare_tiny_stories(tokenizer, config.tiny_stories_megabytes)
    held_out_token_count = config.validation_batch_count * config.batch_size * config.sequence_length
    text_batches = endless_batches(TextWindowDataset(stories[:-held_out_token_count], config.sequence_length), config.batch_size, padding, shuffling)
    held_out = DataLoader(TextWindowDataset(stories[-held_out_token_count:], config.sequence_length), config.batch_size, collate_fn=lambda samples: collate(samples, padding))
    encoder = SampleEncoder(tokenizer, model_config.vision_config, config.min_image_pixels, config.max_image_pixels)
    caption_batches = endless_batches(ImageCaptionDataset(prepare_shapes(config.shapes_image_count), encoder), config.caption_batch_size, padding, shuffling)

    model = ConditionalGenerationModel(model_config).to(device)
    store = RunStore(identity)
    store.save_configs(model_config_json, config)
    run = TrainingRunType(
        identity=identity,
        device=device.type,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        snapshots_directory=store.snapshots_directory,
        results_directory=store.results_directory,
    )
    batches = _interleaved(text_batches, caption_batches, config.caption_batch_every)
    return run, _persisted(train(model, model_config.text_config, batches, list(held_out), config, device), model, store, config)
