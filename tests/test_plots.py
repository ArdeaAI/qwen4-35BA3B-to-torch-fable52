from pathlib import Path

import pytest

from qwentorch.data.plots import render_training_figure
from qwentorch.types.run import TrainingStepType


# Without drafts the figure has one panel fewer.
@pytest.mark.parametrize("draft_loss", [None, 9.0])
def test_figure_renders_for_a_run_with_text_batches_only_and_no_validation(tmp_path: Path, draft_loss: float | None) -> None:
    def step(number: int) -> TrainingStepType:
        return TrainingStepType(
            step=number,
            next_token_loss=10.0 / number,
            load_balancing_loss=8.0,
            indexer_loss=0.2,
            learning_rate=1e-3,
            tokens_per_second=5000.0,
            image_count=0,
            attention_is_dense=False,
            draft_loss=draft_loss,
        )

    path = render_training_figure([step(number) for number in range(1, 6)], tmp_path / "training.png")

    assert path.read_bytes().startswith(b"\x89PNG")
