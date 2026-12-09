"""Use-case: run a training job and yield its events."""

from collections.abc import Generator, Iterator
from dataclasses import replace
from datetime import datetime
from itertools import count

import torch
from torch.utils.data import DataLoader, Dataset, Subset

from qwentorch.api.device import best_device
from qwentorch.api.runs import find_run
from qwentorch.data.datasets import (
    ConversationDataset,
    ImageCaptionDataset,
    TextWindowDataset,
    collate,
    endless_batches,
    prepare_shape_conversations,
    prepare_shapes,
    prepare_story_conversations,
    prepare_tiny_stories,
)
from qwentorch.data.plots import render_training_figure
from qwentorch.data.run_store import RunStore, load_snapshot
from qwentorch.data.tokenizer import SampleEncoder, Tokenizer, load_tokenizer
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.training.loop import train
from qwentorch.types.batch import BatchType, SampleType
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.run import RunIdentityType, TrainingRunType, TrainingStepType
from qwentorch.types.training_config import TrainingConfigType


def _datasets(config: TrainingConfigType, tokenizer: Tokenizer, encoder: SampleEncoder) -> tuple[Dataset[SampleType], Dataset[SampleType], Dataset[SampleType]]:
    """A stage's data: text to train on, text held out, and images with their text.

    Pre-training reads raw documents, stories and captioned shapes. Post-training reads conversations made from the same two:
    requests for a story, and questions about a shape.
    """
    held_out_count = config.validation_batch_count * config.batch_size
    if config.stage == "pretrain":
        stories = prepare_tiny_stories(tokenizer, config.tiny_stories_megabytes)
        held_out_token_count = held_out_count * config.sequence_length
        text, held_out_text = (TextWindowDataset(tokens, config.sequence_length) for tokens in (stories[:-held_out_token_count], stories[-held_out_token_count:]))
        return text, held_out_text, ImageCaptionDataset(prepare_shapes(config.shapes_image_count), encoder)
    requests = ConversationDataset(prepare_story_conversations(config.tiny_stories_megabytes), encoder, config.sequence_length)
    first_held_out = len(requests) - held_out_count
    questions = ConversationDataset(prepare_shape_conversations(config.shapes_image_count), encoder, config.sequence_length)
    return Subset(requests, range(first_held_out)), Subset(requests, range(first_held_out, len(requests))), questions


def _interleaved(text_batches: Iterator[BatchType], image_batches: Iterator[BatchType], image_batch_every: int) -> Iterator[BatchType]:
    for step in count(1):
        yield next(image_batches if step % image_batch_every == 0 else text_batches)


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
        ValueError: The slug, the starting run, the model config, or the amount of data does not work.
    """
    # First, so a bad slug fails before any download.
    identity = RunIdentityType(started_at=datetime.now(), slug=config.slug)
    torch.manual_seed(config.seed)
    shuffling = torch.Generator().manual_seed(config.seed)
    device = best_device()
    starting_run = find_run(config.starting_run, stage="pretrain") if config.stage == "posttrain" else None
    if starting_run:
        # Saved as resolved: the run's settings then name the weights and the model it really started from.
        config = replace(config, starting_run=starting_run.name, model_config_path=starting_run.model_config_path)
    model_config_json = config.model_config_path.read_text()
    model_config = Qwen4ConfigType.from_json(model_config_json)

    tokenizer = load_tokenizer()
    padding = tokenizer.end_of_text_id
    encoder = SampleEncoder(tokenizer, model_config.vision_config, config.min_image_pixels, config.max_image_pixels)
    text, held_out_text, images_with_text = _datasets(config, tokenizer, encoder)
    text_batches = endless_batches(text, config.batch_size, padding, shuffling)
    image_batches = endless_batches(images_with_text, config.caption_batch_size, padding, shuffling)
    held_out = DataLoader(held_out_text, config.batch_size, collate_fn=lambda samples: collate(samples, padding))

    model = ConditionalGenerationModel(model_config)
    if starting_run:
        load_snapshot(model, starting_run.snapshot_paths[-1])
    model.to(device)
    store = RunStore(identity)
    store.save_configs(model_config_json, config)
    run = TrainingRunType(
        identity=identity,
        device=device.type,
        parameter_count=sum(parameter.numel() for parameter in model.parameters()),
        snapshots_directory=store.snapshots_directory,
        results_directory=store.results_directory,
    )
    batches = _interleaved(text_batches, image_batches, config.caption_batch_every)
    return run, _persisted(train(model, model_config.text_config, batches, list(held_out), config, device), model, store, config)
