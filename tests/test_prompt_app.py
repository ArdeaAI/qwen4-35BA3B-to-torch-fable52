import sys
from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from qwentorch.app import prompt
from qwentorch.types.generation_config import GenerationConfigType
from qwentorch.types.run import StoredRunType
from qwentorch.types.training_config import TrainingConfigType, TrainingStageType


def stored_run(stage: TrainingStageType = "pretrain") -> StoredRunType:
    return StoredRunType(
        name="my-run",
        model_config_path=Path("config.json"),
        snapshot_paths=(Path("models/my-run/step-0000001.pt"),),
        results_directory=Path("results/my-run"),
        training_config=TrainingConfigType.for_stage(stage),
    )


def test_arguments_become_a_prompt_and_a_typed_generation_config(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    received = []

    def fake_start_generation(parts: Sequence[str | Path], config: GenerationConfigType, run_name: str | None) -> tuple[StoredRunType, Iterator[str]]:
        received.append((parts, config, run_name))
        return stored_run(), iter([" there", " was [a] model"])

    monkeypatch.setattr(prompt, "start_generation", fake_start_generation)
    monkeypatch.setattr(sys, "argv", ["prompt", "Once upon a time", "--image", "cat.png", "--run", "my-run", "--temperature", "0.5", "--max-new-tokens", "9"])

    prompt.main()

    assert received == [([Path("cat.png"), "Once upon a time"], GenerationConfigType(temperature=0.5, max_new_tokens=9), "my-run")]
    # The pieces join into running text, brackets and all.
    assert capsys.readouterr().out == "models/my-run/step-0000001.pt\nOnce upon a time there was [a] model\n"


def test_a_post_trained_run_replies_on_its_own_line(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(prompt, "start_generation", lambda parts, config, run_name: (stored_run("posttrain"), iter(["A", " circle"])))
    monkeypatch.setattr(sys, "argv", ["prompt", "What shape is it?"])

    prompt.main()

    assert capsys.readouterr().out == "models/my-run/step-0000001.pt\nWhat shape is it?\nA circle\n"


def test_an_interrupt_ends_the_text_cleanly(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    def interrupted_pieces() -> Iterator[str]:
        yield " there"
        raise KeyboardInterrupt

    monkeypatch.setattr(prompt, "start_generation", lambda parts, config, run_name: (stored_run(), interrupted_pieces()))
    monkeypatch.setattr(sys, "argv", ["prompt", "Once"])

    prompt.main()

    assert capsys.readouterr().out == "models/my-run/step-0000001.pt\nOnce there\n"


@pytest.mark.parametrize(("arguments", "message"), [(["--top-p", "0"], "top_p must be above 0"), ([], "no run has left a snapshot")])
def test_an_unusable_request_exits_with_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], arguments: list[str], message: str
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["prompt", "Once upon a time", *arguments])

    with pytest.raises(SystemExit) as exit_info:
        prompt.main()

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
