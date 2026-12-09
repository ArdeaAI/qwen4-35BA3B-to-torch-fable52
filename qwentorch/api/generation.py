"""Use-case: load a snapshot and yield generated tokens for a prompt."""

from collections.abc import Iterator, Sequence
from pathlib import Path

from qwentorch.api.device import best_device
from qwentorch.api.runs import find_run
from qwentorch.data.datasets import CONVERSATION_REASONING_EFFORT
from qwentorch.data.run_store import load_snapshot
from qwentorch.data.tokenizer import SampleEncoder, load_tokenizer
from qwentorch.inference.generate import generate
from qwentorch.model.conditional_generation import ConditionalGenerationModel
from qwentorch.types.chat import ChatMessageType
from qwentorch.types.generation_config import GenerationConfigType
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.run import StoredRunType


def start_generation(parts: Sequence[str | Path], config: GenerationConfigType, run_name: str | None = None) -> tuple[StoredRunType, Iterator[str]]:
    """Loads a run's latest snapshot and prompts it the way the run was trained.

    A pre-trained run is given the prompt as the start of a document, and continues it.
    A post-trained run is given it as a user's turn in a conversation, and replies.

    Args:
        parts: The prompt: text, and images as file paths, in reading order.
        config: How much to generate and how to pick each token.
        run_name: The run's directory name under `models/`. Omitted, the latest run.

    Returns:
        The run, and the model's text in pieces. The model generates as they are read, and stops at the end of the document or of its turn.

    Raises:
        ValueError: The run does not exist, or the prompt is empty.
        FileNotFoundError: An image of the prompt does not exist.
    """
    run = find_run(run_name)
    if not any(parts):
        raise ValueError("the prompt is empty")
    model_config = Qwen4ConfigType.from_json(run.model_config_path.read_text())
    tokenizer = load_tokenizer()
    # Images are sized as they were in training.
    encoder = SampleEncoder(tokenizer, model_config.vision_config, run.training_config.min_image_pixels, run.training_config.max_image_pixels)
    if run.training_config.stage == "posttrain":
        prompt = encoder.encode_chat([ChatMessageType(role="user", content=tuple(parts))], CONVERSATION_REASONING_EFFORT, add_generation_prompt=True)
    else:
        prompt = encoder.encode_prompt(parts)

    device = best_device()
    model = ConditionalGenerationModel(model_config).eval()
    load_snapshot(model, run.snapshot_paths[-1])
    model.to(device)
    stop_token_ids = {tokenizer.end_of_text_id, tokenizer.end_of_turn_id}
    token_ids = generate(model, prompt.token_ids.to(device), [image.to(device) for image in prompt.images], config, stop_token_ids)
    return run, tokenizer.decode_stream(token_ids)
