import os
import pty
import re
import select
import subprocess
import sys
import termios
import time
from collections.abc import Iterator, Sequence
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path

import pytest

from qwentorch.app import tui
from qwentorch.app.tui import Field, Form, Generation, Menu, Runs, Screen, Training, newest_lines, press
from qwentorch.data import datasets
from qwentorch.data.run_store import RunStore, load_steps
from qwentorch.data.tokenizer import Tokenizer
from qwentorch.types.generation_config import GenerationConfigType
from qwentorch.types.run import RunIdentityType, StoredRunType, TrainingRunType, TrainingStepType
from qwentorch.types.training_config import TrainingConfigType, TrainingStageType

STEP = TrainingStepType(step=1, next_token_loss=5.0, load_balancing_loss=8.1, indexer_loss=0.3, learning_rate=1e-3, tokens_per_second=5e3, image_count=0, attention_is_dense=True)
UP, DOWN, ENTER, SPACE, BACKSPACE, CTRL_C = b"\x1b[A", b"\x1b[B", b"\r", b" ", b"\x7f", b"\x03"


def store_run(day: int, slug: str, stage: TrainingStageType = "pretrain") -> str:
    """A past run in the working directory. Returns its name."""
    store = RunStore(RunIdentityType(started_at=datetime(2026, 12, day, 12), slug=slug))
    store.save_configs("{}", TrainingConfigType(stage=stage, slug=slug))
    (store.snapshots_directory / "step-0000001.pt").touch()
    store.record(STEP)
    return store.snapshots_directory.name


def press_each(screens: list[Screen], *keys: str) -> None:
    for key in keys:
        press(screens, key)


@pytest.fixture
def no_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize(("downs", "title"), [(0, "Pre-train"), (1, "Post-train"), (2, "Prompt")])
def test_arrows_move_and_enter_or_space_opens(no_runs: None, downs: int, title: str) -> None:
    for open_key in ("Enter", " "):
        screens: list[Screen] = [Menu()]

        press_each(screens, "Up", *["Down"] * downs, open_key)

        assert isinstance(screens[-1], Form) and screens[-1].title == title


def test_backspace_closes_the_open_screen_but_the_menu_and_q_closes_all(no_runs: None) -> None:
    screens: list[Screen] = [Menu()]

    press_each(screens, *["Down"] * 9, "Enter")  # past the menu's end
    assert [type(screen) for screen in screens] == [Menu, Runs]
    press_each(screens, "Backspace", "Backspace")
    assert [type(screen) for screen in screens] == [Menu]
    press_each(screens, "Enter", "q")
    assert screens == []


def test_a_field_being_typed_takes_every_key_until_enter(no_runs: None) -> None:
    screens: list[Screen] = [Menu()]

    press_each(screens, "Enter", "Down", "Down", "Down", " ", *["Backspace"] * 4, "7", "q", " ", "Up", "Backspace", "Backspace", "Enter")
    form = screens[-1]
    assert isinstance(form, Form) and form.fields[3] == Field("step_count", "7") and not form.is_typing
    press(screens, "Enter")

    training = screens[-1]
    assert isinstance(training, Training) and training.config == replace(TrainingConfigType(), step_count=7)


@pytest.mark.parametrize(("value", "problem"), [("0", "step_count must be at least 1"), ("many", "step_count cannot be 'many'")])
def test_a_setting_that_does_not_work_keeps_the_form_open_and_says_why(no_runs: None, value: str, problem: str) -> None:
    screens: list[Screen] = [Menu()]

    press_each(screens, "Enter", "Down", "Down", "Down", " ", *["Backspace"] * 4, *value, "Enter", "Enter")

    form = screens[-1]
    assert isinstance(form, Form) and form.problem == problem


def test_post_training_starts_from_the_latest_pre_trained_run_or_one_stepped_to_with_space(no_runs: None) -> None:
    base, chat = store_run(8, "base"), store_run(9, "chat", "posttrain")
    screens: list[Screen] = [Menu()]

    press_each(screens, "Down", "Enter")
    form = screens[-1]
    assert isinstance(form, Form) and form.fields[0] == Field("starting_run", "the latest pre-trained run", ["the latest pre-trained run", chat, base])
    press(screens, "Enter")
    training = screens[-1]
    assert isinstance(training, Training) and training.config == TrainingConfigType.for_stage("posttrain")

    press_each(screens, "Backspace", " ", " ", "Enter")
    training = screens[-1]
    assert isinstance(training, Training) and training.config.starting_run == base
    press_each(screens, "Backspace", " ")
    assert form.fields[0].value == "the latest pre-trained run"


def fake_training(monkeypatch: pytest.MonkeyPatch, fails_at_step: int | None = None) -> list[object]:
    """Stands in for training with steps that only count. Returns what happened: each run started, then "closed" once it is."""
    events: list[object] = []

    def steps(step_count: int) -> Iterator[TrainingStepType]:
        try:
            for number in range(1, step_count + 1):
                if number == fails_at_step:
                    raise FloatingPointError(f"the loss stopped being a number at step {number}")
                yield replace(STEP, step=number)
        finally:
            events.append("closed")

    def fake_start_training(config: TrainingConfigType) -> tuple[TrainingRunType, Iterator[TrainingStepType]]:
        identity = RunIdentityType(started_at=datetime(2026, 12, 9, 12), slug=config.slug)
        run = TrainingRunType(identity=identity, device="cpu", parameter_count=1_200_000, snapshots_directory=Path("models/run"), results_directory=Path("results/run"))
        run_steps = steps(config.step_count)
        # Kept, so that nothing but a close ends the run: dropped, Python would close it in passing.
        events.append(run_steps)
        return run, run_steps

    monkeypatch.setattr(tui, "start_training", fake_start_training)
    return events


def test_a_training_screen_takes_one_step_per_unit_of_work_then_offers_to_prompt_the_run(no_runs: None, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_training(monkeypatch)
    screen = Training(TrainingConfigType(step_count=2))

    next(screen.job)  # shown as preparing before the wait
    assert (screen.status, screen.steps) == ("Preparing data and model", [])
    next(screen.job)
    assert (screen.title, screen.status, [step.step for step in screen.steps]) == ("20261209_120000-pretrain · 1.2M parameters on cpu", "", [1])
    assert screen.on_key("Enter") is None  # nothing to prompt yet
    assert list(screen.job) == [None]

    assert screen.status == "Finished. Snapshots in models/run, results in results/run."
    assert screen.on_key("Down") is None
    prompt_form = screen.on_key("Enter")
    assert isinstance(prompt_form, Form) and prompt_form.fields[0].value == "20261209_120000-pretrain"


@pytest.mark.parametrize(("key", "screens_left"), [("Backspace", 1), ("q", 0)])
def test_closing_a_training_screen_closes_its_run(monkeypatch: pytest.MonkeyPatch, key: str, screens_left: int) -> None:
    events = fake_training(monkeypatch)
    training = Training(TrainingConfigType(step_count=9))
    screens: list[Screen] = [Menu(), training]
    next(training.job)
    next(training.job)

    press(screens, key)

    assert events[1:] == ["closed"] and len(screens) == screens_left


def test_a_run_whose_loss_stops_being_a_number_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_training(monkeypatch, fails_at_step=2)
    screen = Training(TrainingConfigType(step_count=3))

    assert list(screen.job) == [None, None]  # the wait, then the one step

    assert (screen.status, screen.finished_run_name) == ("the loss stopped being a number at step 2", None)


@pytest.mark.parametrize("error", [ValueError("no pretrain run has left a snapshot"), FileNotFoundError("configs/missing.json")])
def test_a_run_that_cannot_start_says_why(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def refuse(config: TrainingConfigType) -> None:
        raise error

    monkeypatch.setattr(tui, "start_training", refuse)
    screen = Training(TrainingConfigType())

    assert list(screen.job) == [None]

    assert (screen.status, screen.finished_run_name) == (str(error), None)


def stored_run(stage: TrainingStageType) -> StoredRunType:
    return StoredRunType(
        name="my-run",
        model_config_path=Path("config.json"),
        snapshot_paths=(Path("models/my-run/step-0000001.pt"),),
        results_directory=Path("results/my-run"),
        training_config=TrainingConfigType.for_stage(stage),
    )


@pytest.mark.parametrize(("stage", "image", "text"), [("pretrain", "cat.png", "Once there was"), ("posttrain", "", "Once\n there was")])
def test_the_prompt_form_becomes_a_typed_request_and_its_screen_adds_a_piece_per_unit_of_work(
    no_runs: None, monkeypatch: pytest.MonkeyPatch, stage: TrainingStageType, image: str, text: str
) -> None:
    received = []

    def fake_start_generation(parts: Sequence[str | Path], config: GenerationConfigType, run_name: str | None) -> tuple[StoredRunType, Iterator[str]]:
        received.append((parts, config, run_name))
        return stored_run(stage), iter([" there", " was"])

    monkeypatch.setattr(tui, "start_generation", fake_start_generation)
    screens: list[Screen] = [Menu()]

    # The form opens on the text. The image is the row above, the settings follow.
    press_each(screens, "Down", "Down", "Enter", " ", *"Once", "Enter", "Up", " ", *image, "Enter", "Down", "Down", " ", *["Backspace"] * 3, "9", "Enter", "Enter")
    generation = screens[-1]
    assert isinstance(generation, Generation)
    next(generation.job)
    assert (generation.title, generation.text) == ("Loading the snapshot", "")
    next(generation.job)
    assert (generation.title, generation.text) == ("models/my-run/step-0000001.pt", text[: -len(" was")])
    assert list(generation.job) == [None]

    assert received == [([Path(image), "Once"] if image else ["Once"], GenerationConfigType(max_new_tokens=9), None)]
    assert generation.text == text


@pytest.mark.parametrize("error", [ValueError("no run has left a snapshot"), FileNotFoundError("cat.png")])
def test_a_prompt_that_cannot_be_answered_says_why(monkeypatch: pytest.MonkeyPatch, error: Exception) -> None:
    def refuse(parts: Sequence[str | Path], config: GenerationConfigType, run_name: str | None) -> None:
        raise error

    monkeypatch.setattr(tui, "start_generation", refuse)
    generation = Generation(["Once"], GenerationConfigType(), None)

    assert list(generation.job) == [None]

    assert (generation.title, generation.text) == ("Nothing to prompt", str(error))


def test_text_still_being_written_is_wrapped_and_shows_its_newest_lines() -> None:
    assert newest_lines("one two three\n\nfour five", width=9, height=9) == "one two\nthree\n\nfour five"
    assert newest_lines("one two three\n\nfour five", width=9, height=2) == "\nfour five"


def test_runs_are_listed_latest_first_and_enter_prompts_the_selected_one(no_runs: None) -> None:
    screens: list[Screen] = [Runs()]
    press(screens, "Enter")
    assert len(screens) == 1  # no run, nothing to prompt

    first, second = store_run(8, "first"), store_run(9, "second")
    for open_key in ("Enter", " "):
        screens = [Runs()]
        press_each(screens, "Down", open_key)

        form = screens[-1]
        assert isinstance(form, Form) and form.fields[0] == Field("run", first, [second, first])
    assert tui.prompt_form().fields[0].value == second  # unless a run is named, the latest


class TerminalSession:
    """The app in a terminal of its own, driven by the bytes a keyboard sends."""

    def __init__(self, rows: int = 30, columns: int = 100) -> None:
        self.rows, self.columns = rows, columns
        self.terminal, app_side = pty.openpty()
        termios.tcsetwinsize(app_side, (rows, columns))
        self.modes_at_start = termios.tcgetattr(app_side)
        # As under a shell, the terminal is the app's controlling terminal: its ctrl-c reaches the app as a signal.
        launch = "import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); from qwentorch.app.tui import main; main()"
        self.app = subprocess.Popen([sys.executable, "-c", launch], stdin=app_side, stdout=app_side, stderr=app_side, start_new_session=True)
        os.close(app_side)
        self.output = b""

    def _read(self, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline and select.select([self.terminal], [], [], 0.02)[0]:
            try:
                self.output += os.read(self.terminal, 65536)
            except OSError:  # the app has left
                return

    def screen(self) -> str:
        """What the terminal shows: the app's output replayed, cursor moves and all."""
        cells = [[" "] * self.columns for _ in range(self.rows)]
        row = column = 0
        for parameters, command, character in re.findall(r"\x1b\[([0-9;?]*)([A-Za-z])|\x1b[^\[]|([^\x1b])", self.output.decode(errors="replace")):
            if command == "H":
                row, column = (int(number or 1) - 1 for number in (parameters.split(";") + [""])[:2])
            elif command == "J":
                cells = [[" "] * self.columns for _ in range(self.rows)]
            elif character >= " " and row < self.rows and column < self.columns:
                cells[row][column] = character
                column += 1
        return "\n".join("".join(line).rstrip() for line in cells)

    def press(self, *keys: bytes) -> None:
        for key in keys:
            os.write(self.terminal, key)
            self._read(0.05)

    def wait_for(self, pattern: str, seconds: float = 90) -> str:
        """Returns the screen once it shows the pattern."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._read(0.1)
            if re.search(pattern, self.screen()):
                return self.screen()
        raise AssertionError(f"the screen never showed {pattern!r}:\n{self.screen()}")

    def wait_for_exit(self, seconds: float = 60) -> int:
        deadline = time.monotonic() + seconds
        while self.app.poll() is None and time.monotonic() < deadline:
            self._read(0.1)
        self._read(0.1)
        return self.app.wait(timeout=1)


@pytest.fixture
def session(run_config: TrainingConfigType, tokenizer: Tokenizer) -> Iterator[TerminalSession]:
    """The app started in the fixture run's working directory, its stories already there: the app's own process cannot be handed a fake download."""
    datasets.prepare_tiny_stories(tokenizer, run_config.tiny_stories_megabytes)
    session = TerminalSession()
    yield session
    session.app.kill()
    session.app.wait()
    os.close(session.terminal)


def start_run(session: TerminalSession, config: TrainingConfigType) -> None:
    """From the menu: opens the pre-training form, types each setting that differs over its default, and starts."""
    session.wait_for("Pre-train")
    session.press(ENTER)
    for name in (field.name for field in fields(config) if field.name not in ("stage", "starting_run")):  # the form's rows
        default, value = str(getattr(TrainingConfigType(), name)), str(getattr(config, name))
        if value != default:
            session.press(SPACE, BACKSPACE * len(default), value.encode(), ENTER)
        session.press(DOWN)
    session.press(ENTER)


def test_the_app_trains_prompts_and_browses_with_arrows_enter_space_backspace_and_q(session: TerminalSession, run_config: TrainingConfigType) -> None:
    start_run(session, run_config)
    finished = session.wait_for("Finished")
    run_name = next(Path("models").iterdir()).name
    assert f"{run_name} · " in finished and "step 4 of 4" in finished
    # The legend carries each line's latest loss.
    steps = load_steps(Path("results") / run_name)
    text, images = (next(step.next_token_loss for step in reversed(steps) if bool(step.image_count) == has_images) for has_images in (False, True))
    assert f"■ text {text:.2f}   ■ images {images:.2f}   ■ held-out text {steps[-1].validation_loss:.2f}" in finished

    # Enter prompts the finished run. Typed with a ctrl-h in it: a key held with ctrl is not text.
    session.press(ENTER)
    session.wait_for(f"run +{run_name}")
    session.press(SPACE, b"On\x08ce")
    session.wait_for("text +Once█")
    # No tokens is no request. Five is.
    session.press(ENTER, DOWN, SPACE, BACKSPACE * 3, b"0", ENTER, ENTER)
    session.wait_for("max_new_tokens and top_k must be at least 1")
    session.press(SPACE, BACKSPACE, b"5", ENTER, ENTER)
    answered = session.wait_for(f"models/{run_name}/step-0000004.pt")
    assert answered.splitlines()[1].startswith("│Once")

    # Back to the menu, past the prompt form, the finished run and the training form. Then to the runs: the new one, and an older one that stopped early.
    stopped_run_name = store_run(1, "stopped")
    session.press(BACKSPACE, BACKSPACE, BACKSPACE, BACKSPACE, DOWN, DOWN, DOWN, ENTER)
    browsed = session.wait_for("steps      4 of 4")
    assert f"> {run_name}" in browsed and f"snapshot   models/{run_name}/step-0000004.pt" in browsed
    session.press(DOWN)
    assert f"> {stopped_run_name}" in session.wait_for("steps      1 of 1500")

    session.press(b"q")
    assert session.wait_for_exit() == 0
    # The mouse was never asked for, and the terminal is as the app found it.
    assert not re.search(rb"\x1b\[\?(9|100[0-6]|1015)h", session.output)
    assert session.output.endswith(b"\x1b[?1049l\x1b[?25h") and termios.tcgetattr(session.terminal) == session.modes_at_start


def test_ctrl_c_interrupts_a_run_which_leaves_its_latest_snapshot(session: TerminalSession, run_config: TrainingConfigType) -> None:
    session.wait_for("Pre-train")
    session.press(DOWN, DOWN, DOWN, ENTER)
    session.wait_for("No run has left a snapshot yet")
    session.press(BACKSPACE, UP, UP, UP)
    start_run(session, replace(run_config, step_count=100_000, snapshot_every=100_000, validate_every=100_000))
    session.wait_for(r"step [1-9]\d* of 100000")
    # While the app runs, ctrl-c is the terminal's one signal key: a suspend or a quit would leave the screen as the app drew it.
    modes = termios.tcgetattr(session.terminal)
    unset = bytes([os.fpathconf(session.terminal, "PC_VDISABLE")])
    assert modes[3] & termios.ISIG and (modes[6][termios.VINTR], modes[6][termios.VSUSP], modes[6][termios.VQUIT]) == (CTRL_C, unset, unset)

    session.press(CTRL_C)

    assert session.wait_for_exit() == 130
    (run_directory,) = Path("models").iterdir()
    assert re.fullmatch(r"config\.json step-\d{7}\.pt", " ".join(sorted(path.name for path in run_directory.iterdir())))
    assert (Path("results") / run_directory.name / "training.png").exists()
    assert session.output.endswith(b"\x1b[?1049l\x1b[?25h") and termios.tcgetattr(session.terminal) == session.modes_at_start
