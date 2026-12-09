"""`uv run app`: keyboard-driven TUI over training, prompting, and run browsing."""

import os
import sys
import termios
import textwrap
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, fields, replace
from pathlib import Path

import pyratatui as ratatui

from qwentorch.api.generation import start_generation
from qwentorch.api.runs import list_runs, run_steps
from qwentorch.api.training import start_training
from qwentorch.types.generation_config import GenerationConfigType
from qwentorch.types.run import TrainingStepType
from qwentorch.types.training_config import TrainingConfigType, TrainingStageType

_LATEST_PRE_TRAINED = "the latest pre-trained run"
# The run figure's colors, see `qwentorch.data.plots`.
_TEXT_BATCHES, _IMAGE_BATCHES, _HELD_OUT = ratatui.Color.rgb(0x25, 0x7D, 0xE0), ratatui.Color.rgb(0xF4, 0x72, 0x30), ratatui.Color.rgb(0x00, 0xB8, 0x94)


class Screen:
    """One view. The loop draws the open screen, hands it keys, and between frames lets its job do one unit of work."""

    is_typing = False  # a field being typed takes every key, `q` and backspace included
    job: Generator[None] = (_ for _ in ())  # each `next` is one unit of work: a training step, a piece of generated text. Closing it ends the work

    def draw(self, frame: ratatui.Frame) -> None:
        raise NotImplementedError

    def on_key(self, key: str) -> Screen | None:
        """Returns the screen the key opens, if any."""
        return None


def _block(title: str, keys: str) -> ratatui.Block:
    return ratatui.Block().bordered().title(f" {title} ").title_bottom(f" {keys} ")


def _split(area: ratatui.Rect, *sizes: int, side_by_side: bool = False) -> list[ratatui.Rect]:
    """Cuts an area into rows, or into columns. A size of 0 takes the space the others leave."""
    constraints = [ratatui.Constraint.length(size) if size else ratatui.Constraint.fill(1) for size in sizes]
    return ratatui.Layout().direction(ratatui.Direction.Horizontal if side_by_side else ratatui.Direction.Vertical).constraints(constraints).split(area)


def newest_lines(text: str, width: int, height: int) -> str:
    """The text wrapped to a width, cut to the last lines that fit a height: what a reader of text still being written wants in view."""
    lines = [line for paragraph in text.split("\n") for line in textwrap.wrap(paragraph, max(width, 1)) or [""]]
    return "\n".join(lines[-height:])


def _moved(selected: int, key: str, row_count: int) -> int:
    return min(max(selected + {"Up": -1, "Down": 1}.get(key, 0), 0), max(row_count - 1, 0))


def _draw_rows(frame: ratatui.Frame, area: ratatui.Rect, block: ratatui.Block, rows: Sequence[str], selected: int) -> None:
    state = ratatui.ListState()
    state.select(selected)
    frame.render_stateful_list(ratatui.List([ratatui.ListItem(row) for row in rows]).block(block).highlight_symbol("> ").highlight_style(ratatui.Style().reversed()), area, state)


def _draw_losses(frame: ratatui.Frame, area: ratatui.Rect, steps: Sequence[TrainingStepType], step_count: int) -> None:
    """Next-token loss over the steps, as in the run's figure: text batches, image batches, and held-out text."""
    kinds = (
        ("text", _TEXT_BATCHES, [(float(step.step), step.next_token_loss) for step in steps if not step.image_count]),
        ("images", _IMAGE_BATCHES, [(float(step.step), step.next_token_loss) for step in steps if step.image_count]),
        ("held-out text", _HELD_OUT, [(float(step.step), step.validation_loss) for step in steps if step.validation_loss is not None]),
    )
    drawn = [(name, ratatui.Style().fg(color), points) for name, color, points in kinds if points]
    # The legend names each line and carries its latest value.
    legend = [span for name, style, points in drawn for span in (ratatui.Span("■ ", style), ratatui.Span(f"{name} {points[-1][1]:.2f}   "))]
    highest = max((loss for _, _, points in drawn for _, loss in points), default=1.0)
    step_axis = ratatui.Axis().title("step").bounds(0, step_count).labels(["0", str(step_count)])
    loss_axis = ratatui.Axis().title("loss").bounds(0, highest).labels(["0", f"{highest:.1f}"])
    lines = [ratatui.Dataset(points).marker(ratatui.Marker.Braille).graph_type(ratatui.GraphType.Line).style(style) for _, style, points in drawn]
    legend_area, chart_area = _split(area, 1, 0)
    frame.render_widget(ratatui.Paragraph(ratatui.Text([ratatui.Line(legend)])), legend_area)
    frame.render_widget(ratatui.Chart(lines).x_axis(step_axis).y_axis(loss_axis), chart_area)


class Menu(Screen):
    def __init__(self) -> None:
        self.selected = 0
        self.entries: tuple[tuple[str, Callable[[], Screen]], ...] = (
            ("Pre-train   a model on stories and captioned shapes, from random weights", lambda: training_form("pretrain")),
            ("Post-train  a pre-trained run on conversations", lambda: training_form("posttrain")),
            ("Prompt      a run's latest snapshot", prompt_form),
            ("Runs        past runs, their settings and losses", Runs),
        )

    def draw(self, frame: ratatui.Frame) -> None:
        _draw_rows(frame, frame.area, _block("qwentorch", "↑↓ move · enter open · q quit"), [label for label, _ in self.entries], self.selected)

    def on_key(self, key: str) -> Screen | None:
        self.selected = _moved(self.selected, key, len(self.entries))
        return self.entries[self.selected][1]() if key in ("Enter", " ") else None


@dataclass
class Field:
    name: str
    value: str
    choices: Sequence[str] = ()  # a field with choices steps through them, any other is typed


class Form(Screen):
    """Settings to change, then go: `submit` turns the values into the next screen, or raises what is wrong with them."""

    def __init__(self, title: str, form_fields: list[Field], submit: Callable[[dict[str, str]], Screen], selected: int = 0) -> None:
        self.title, self.fields, self.submit, self.selected = title, form_fields, submit, selected
        self.problem = ""

    def draw(self, frame: ratatui.Frame) -> None:
        keys = "type · backspace delete · enter done" if self.is_typing else "↑↓ move · space change · enter start · backspace back · q quit"
        rows = [f"{field.name:<28}{field.value}" for field in self.fields]
        if self.is_typing:
            rows[self.selected] += "█"
        rows_area, problem_area = _split(frame.area, 0, 1)
        _draw_rows(frame, rows_area, _block(self.title, keys), rows, self.selected)
        frame.render_widget(ratatui.Paragraph.from_string(self.problem).style(ratatui.Style().fg(ratatui.Color.red())), problem_area)

    def on_key(self, key: str) -> Screen | None:
        field = self.fields[self.selected]
        if self.is_typing:
            if key == "Enter":
                self.is_typing = False
            elif key == "Backspace":
                field.value = field.value[:-1]
            elif len(key) == 1:
                field.value += key
        elif key == " " and field.choices:
            field.value = field.choices[(field.choices.index(field.value) + 1) % len(field.choices)]
        elif key == " ":
            self.is_typing = True
        elif key == "Enter":
            try:
                return self.submit({field.name: field.value for field in self.fields})
            except ValueError as error:
                self.problem = str(error)
        else:
            self.selected = _moved(self.selected, key, len(self.fields))
        return None


def _typed[ConfigType: (TrainingConfigType, GenerationConfigType)](defaults: ConfigType, values: Mapping[str, str]) -> ConfigType:
    """`defaults` with the typed values in their place, each read as the type of the value it replaces.

    Raises:
        ValueError: A value cannot be read as its type, or the settings do not work together.
    """
    changes = {}
    for name, value in values.items():
        try:
            changes[name] = type(getattr(defaults, name))(value)
        except ValueError:
            raise ValueError(f"{name} cannot be {value!r}") from None
    return replace(defaults, **changes)


def training_form(stage: TrainingStageType) -> Form:
    """Every training setting, at the stage's defaults."""
    defaults = TrainingConfigType.for_stage(stage)
    form_fields = [Field(field.name, str(getattr(defaults, field.name))) for field in fields(defaults) if field.name not in ("stage", "starting_run")]
    if stage == "posttrain":
        form_fields.insert(0, Field("starting_run", _LATEST_PRE_TRAINED, [_LATEST_PRE_TRAINED, *(run.name for run in reversed(list_runs()))]))

    def submit(values: dict[str, str]) -> Screen:
        starting_run = values.pop("starting_run", _LATEST_PRE_TRAINED)
        return Training(replace(_typed(defaults, values), starting_run=None if starting_run == _LATEST_PRE_TRAINED else starting_run))

    return Form("Pre-train" if stage == "pretrain" else "Post-train", form_fields, submit)


def prompt_form(run_name: str | None = None) -> Form:
    """The prompt and every generation setting, for the named run or else the latest."""
    run_names = [run.name for run in reversed(list_runs())]
    defaults = GenerationConfigType()
    form_fields = [Field("run", run_name or next(iter(run_names), ""), run_names), Field("image", ""), Field("text", "")]
    form_fields += [Field(field.name, str(getattr(defaults, field.name))) for field in fields(defaults)]

    def submit(values: dict[str, str]) -> Screen:
        run, image, text = (values.pop(name) for name in ("run", "image", "text"))
        return Generation([*([Path(image)] if image else []), text], _typed(defaults, values), run or None)

    # Opens on the text.
    return Form("Prompt", form_fields, submit, selected=2)


class Training(Screen):
    """A run in progress: each unit of work is one optimizer step."""

    def __init__(self, config: TrainingConfigType) -> None:
        self.config = config
        self.title, self.status = config.slug, "Preparing data and model"
        self.steps: list[TrainingStepType] = []
        self.finished_run_name: str | None = None
        self.job = self._train()

    def _train(self) -> Generator[None]:
        yield  # drawn once before the wait for the data and the model
        try:
            run, steps = start_training(self.config)
            self.title, self.status = f"{run.identity.name} · {run.parameter_count / 1e6:.1f}M parameters on {run.device}", ""
            # Closing the screen closes the run, which then leaves its latest snapshot and its figure.
            with closing(steps):
                for step in steps:
                    self.steps.append(step)
                    yield
        except (ValueError, OSError, FloatingPointError) as error:
            # Settings that do not work, or a loss that stopped being a number.
            self.status = str(error)
            return
        self.finished_run_name = run.identity.name
        self.status = f"Finished. Snapshots in {run.snapshots_directory}, results in {run.results_directory}."

    def draw(self, frame: ratatui.Frame) -> None:
        block = _block(self.title, "enter prompt it · backspace back · q quit" if self.finished_run_name else "backspace stop · q stop and quit")
        progress_area, status_area, losses_area = _split(block.inner(frame.area), 1, 2, 0)
        frame.render_widget(block, frame.area)
        label = f"step {len(self.steps)} of {self.config.step_count}"
        if self.steps:
            label += f"   rate {self.steps[-1].learning_rate:.1e}   {self.steps[-1].tokens_per_second:,.0f} tokens/s"
        frame.render_widget(ratatui.Gauge().ratio(len(self.steps) / self.config.step_count).label(label), progress_area)
        frame.render_widget(ratatui.Paragraph.from_string(self.status).wrap(True), status_area)
        _draw_losses(frame, losses_area, self.steps, self.config.step_count)

    def on_key(self, key: str) -> Screen | None:
        return prompt_form(self.finished_run_name) if key == "Enter" and self.finished_run_name else None


class Generation(Screen):
    """A prompt being answered: each unit of work is one piece of the model's text."""

    def __init__(self, parts: Sequence[str | Path], config: GenerationConfigType, run_name: str | None) -> None:
        self.title, self.text = "Loading the snapshot", ""
        self.job = self._generate(parts, config, run_name)

    def _generate(self, parts: Sequence[str | Path], config: GenerationConfigType, run_name: str | None) -> Generator[None]:
        yield  # drawn once before the wait for the snapshot
        try:
            run, pieces = start_generation(parts, config, run_name)
        except (ValueError, OSError) as error:
            self.title, self.text = "Nothing to prompt", str(error)
            return
        self.title = str(run.snapshot_paths[-1])
        # A pre-trained run continues the prompt. A post-trained run replies to it, on a line of its own.
        self.text = str(parts[-1]) + ("\n" if run.training_config.stage == "posttrain" else "")
        for piece in pieces:
            self.text += piece
            yield

    def draw(self, frame: ratatui.Frame) -> None:
        block = _block(self.title, "backspace back · q quit")
        area = block.inner(frame.area)
        frame.render_widget(ratatui.Paragraph.from_string(newest_lines(self.text, area.width, area.height)).block(block), frame.area)


class Runs(Screen):
    """Past runs, latest first, with the selected run's settings and losses beside them."""

    def __init__(self) -> None:
        self.runs = list_runs()[::-1]
        self.selected = 0
        self.steps: dict[str, list[TrainingStepType]] = {}  # read once per run looked at

    def draw(self, frame: ratatui.Frame) -> None:
        rows_area, run_area = _split(frame.area, 36, 0, side_by_side=True)
        _draw_rows(frame, rows_area, _block("Runs", "↑↓ move · enter prompt it"), [run.name for run in self.runs], self.selected)
        if not self.runs:
            frame.render_widget(ratatui.Paragraph.from_string("No run has left a snapshot yet.").block(_block("", "backspace back · q quit")), run_area)
            return
        run = self.runs[self.selected]
        if run.name not in self.steps:
            self.steps[run.name] = run_steps(run)
        steps, config = self.steps[run.name], run.training_config
        block = _block(run.name, "backspace back · q quit")
        summary_area, losses_area = _split(block.inner(run_area), 4, 0)
        summary = f"stage      {config.stage}" + (f", from {config.starting_run}" if config.starting_run else "")
        summary += f"\nsteps      {len(steps)} of {config.step_count}\nsnapshot   {run.snapshot_paths[-1]}\nfigure     {run.results_directory / 'training.png'}"
        frame.render_widget(block, run_area)
        frame.render_widget(ratatui.Paragraph.from_string(summary), summary_area)
        _draw_losses(frame, losses_area, steps, config.step_count)

    def on_key(self, key: str) -> Screen | None:
        self.selected = _moved(self.selected, key, len(self.runs))
        return prompt_form(self.runs[self.selected].name) if key in ("Enter", " ") and self.runs else None


def press(screens: list[Screen], key: str) -> None:
    """Hands a key to the open screen. Unless a field is being typed, `q` closes every screen and backspace the open one."""
    if screens[-1].is_typing or key not in ("q", "Backspace"):
        if opened := screens[-1].on_key(key):
            screens.append(opened)
    elif key == "q":
        while screens:
            screens.pop().job.close()
    elif len(screens) > 1:  # the menu stays
        screens.pop().job.close()


def _keep_interrupt_key() -> None:
    """Gives ctrl-c back to the terminal: it interrupts as in any program, even in the middle of a step.

    The TUI's raw mode hands every key to the app as a key press, ctrl-c included.
    """
    terminal = sys.stdin.fileno()
    attributes = termios.tcgetattr(terminal)
    attributes[3] |= termios.ISIG  # the terminal turns its signal keys into signals again
    # Only ctrl-c: a suspend (ctrl-z) or a quit (ctrl-backslash) would leave the screen as the app drew it.
    attributes[6][termios.VQUIT] = attributes[6][termios.VSUSP] = bytes([os.fpathconf(terminal, "PC_VDISABLE")])
    termios.tcsetattr(terminal, termios.TCSANOW, attributes)


def main() -> None:
    screens: list[Screen] = [Menu()]
    try:
        # The terminal's alternate screen, keys only: the mouse stays the terminal's.
        with ratatui.Terminal() as terminal:
            _keep_interrupt_key()
            while screens:
                terminal.draw(screens[-1].draw)
                # One unit of the open screen's work per frame. A busy screen does not wait for a key, and no frame waits for a second one.
                wait_milliseconds = 100 if next(screens[-1].job, False) is False else 0
                while screens and (event := terminal.poll_event(wait_milliseconds)):
                    wait_milliseconds = 0
                    if not (event.ctrl or event.alt):
                        press(screens, event.code)
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    finally:
        for screen in screens:
            screen.job.close()
