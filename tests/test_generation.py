from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch

from qwentorch.api import generation
from qwentorch.api.generation import start_generation
from qwentorch.api.training import start_training
from qwentorch.data.tokenizer import Tokenizer
from qwentorch.types.generation_config import GenerationConfigType
from qwentorch.types.model_config import Qwen4ConfigType
from qwentorch.types.training_config import TrainingConfigType

FEW_TOKENS = GenerationConfigType(max_new_tokens=6)


def test_a_trained_run_continues_text_and_images(run_config: TrainingConfigType) -> None:
    run, steps = start_training(run_config)
    list(steps)
    # Only the latest snapshot can be loaded now.
    (run.snapshots_directory / "step-0000002.pt").write_bytes(b"not a snapshot")
    image_path = next(Path("datasets/shapes").rglob("*.png"))

    latest_run, pieces = start_generation(["Story 1: once"], FEW_TOKENS)
    named_run, pieces_after_image = start_generation([image_path, "a"], FEW_TOKENS, run.identity.name)

    assert latest_run == named_run
    assert (latest_run.name, latest_run.snapshot_paths[-1]) == (run.identity.name, run.snapshots_directory / "step-0000004.pt")
    assert all(isinstance(piece, str) for piece in [*pieces, *pieces_after_image])
    with pytest.raises(ValueError, match="the prompt is empty"):
        start_generation([""], FEW_TOKENS)
    with pytest.raises(FileNotFoundError):
        start_generation([Path("missing.png")], FEW_TOKENS)


def test_generation_is_set_up_from_the_run(run_config: TrainingConfigType, micro_config: Qwen4ConfigType, tokenizer: Tokenizer, monkeypatch: pytest.MonkeyPatch) -> None:
    run, steps = start_training(replace(run_config, max_image_pixels=32 * 32))
    list(steps)
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(generation, "generate", lambda model, token_ids, images, config, stop_token_ids: calls.append(locals()) or iter(()))

    start_generation([next(Path("datasets/shapes").rglob("*.png")), "a"], FEW_TOKENS)

    (call,) = calls
    snapshot = torch.load(run.snapshots_directory / "step-0000004.pt", map_location="cpu", weights_only=True)
    assert all(torch.equal(tensor.cpu(), snapshot[name]) for name, tensor in call["model"].state_dict().items())
    assert not call["model"].training
    # A 64-pixel shape shrunk to this run's 32 x 32 pixels is one image token. At the official size it would be many.
    assert (call["token_ids"] == micro_config.image_token_id).sum() == 1
    assert (call["config"], call["stop_token_ids"]) == (FEW_TOKENS, {tokenizer.end_of_text_id})
