"""Use-case: load a snapshot and yield generated tokens for a prompt."""

from collections.abc import Iterator, Sequence
from pathlib import Path

import torch

from qwentorch.api.device import best_device
from qwentorch.api.runs import find_run
from qwentorch.data.run_store import load_training_config
from qwentorch.data.tokenizer import SampleEncoder, load_tokenizer
from qwentorch.inference.generate import generate
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.generation_config import GenerationConfigType
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.run import StoredRunType


def start_generation(parts: Sequence[str | Path], config: GenerationConfigType, run_name: str | None = None) -> tuple[StoredRunType, Iterator[str]]:
    """Loads a run's latest snapshot and continues a prompt with it.

    Args:
        parts: The prompt: text, and images as file paths, in reading order.
        config: How much to generate and how to pick each token.
        run_name: The run's directory name under `models/`. Omitted, the latest run.

    Returns:
        The run, and the continuation in pieces of text. The model generates as they are read, and stops at the end of the document.

    Raises:
        ValueError: The run does not exist, or the prompt is empty.
        FileNotFoundError: An image of the prompt does not exist.
    """
    run = find_run(run_name)
    model_config = Qwen4ConfigType.from_json(run.model_config_path.read_text())
    # Images are sized as they were in training.
    training_config = load_training_config(run.results_directory)
    tokenizer = load_tokenizer()
    prompt = SampleEncoder(tokenizer, model_config.vision_config, training_config.min_image_pixels, training_config.max_image_pixels).encode_prompt(parts)
    if not len(prompt.token_ids):
        raise ValueError("the prompt is empty")

    device = best_device()
    model = ConditionalGenerationModel(model_config).eval()
    model.load_state_dict(torch.load(run.snapshot_paths[-1], weights_only=True))
    model.to(device)
    token_ids = generate(model, prompt.token_ids.to(device), [image.to(device) for image in prompt.images], config, stop_token_ids={tokenizer.end_of_text_id})
    return run, tokenizer.decode_stream(token_ids)
