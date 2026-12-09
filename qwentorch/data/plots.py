"""Matplotlib figures rendered from a run's stored metrics."""

from collections.abc import Callable, Sequence
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from qwentorch.types.run import TrainingStepType

# A colorblind-safe trio. Orange and green are faint on white, so the legend names every line.
_TEXT_BATCHES, _CAPTION_BATCHES, _VALIDATION = "#257de0", "#f47230", "#00b894"
_INK, _MUTED_INK, _GRID = "#191919", "#666666", "#e6e6e6"
_SMOOTHING_REACH = 12  # steps to either side


def _smoothed(step_numbers: Sequence[int], values: Sequence[float]) -> list[float]:
    """Each value averaged with its neighbors in step, so the curve neither jitters nor lags."""
    nearby = ([value for other, value in zip(step_numbers, values) if abs(other - step) <= _SMOOTHING_REACH] for step in step_numbers)
    return [sum(neighbors) / len(neighbors) for neighbors in nearby]


def _style(panel: Axes, title: str) -> None:
    panel.set_title(title, loc="left", color=_INK, fontsize=11)
    panel.grid(axis="y", color=_GRID, linewidth=0.75)
    panel.set_axisbelow(True)
    panel.tick_params(colors=_MUTED_INK, length=0)
    for side, spine in panel.spines.items():
        spine.set_visible(side == "bottom")
        spine.set_color(_GRID)


def render_training_figure(steps: Sequence[TrainingStepType], path: Path) -> Path:
    """Draws a run's losses, learning rate and speed over its steps.

    Text batches and captioned-image batches are drawn apart: their losses and speeds sit at different levels.
    A thin line is the single steps, the bold line over it their average over nearby steps.

    Args:
        steps: The run's steps so far, in order.
        path: Where the figure is saved.

    Returns:
        `path`.
    """
    figure = Figure(figsize=(14, 8), layout="constrained", facecolor="white")
    panels = figure.subplot_mosaic([["loss"] * 4, ["indexer", "balancing", "rate", "speed"]], height_ratios=(3, 2))
    batch_kinds = (("text", _TEXT_BATCHES, [step for step in steps if not step.image_count]), ("captioned images", _CAPTION_BATCHES, [step for step in steps if step.image_count]))

    def draw(panel: Axes, measure: Callable[[TrainingStepType], float]) -> None:
        for kind, color, kind_steps in batch_kinds:
            if kind_steps:
                step_numbers, values = [step.step for step in kind_steps], [measure(step) for step in kind_steps]
                smoothed = _smoothed(step_numbers, values)
                panel.plot(step_numbers, values, color=color, linewidth=0.6, alpha=0.3)
                panel.plot(step_numbers, smoothed, color=color, linewidth=1.5, label=f"{kind}: {smoothed[-1]:.2f}")

    draw(panels["loss"], lambda step: step.next_token_loss)
    validations = [(step.step, step.validation_loss) for step in steps if step.validation_loss is not None]
    if validations:
        step_numbers, values = zip(*validations)
        label = f"held-out text: {values[-1]:.2f}"
        panels["loss"].plot(step_numbers, values, color=_VALIDATION, linewidth=1.5, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=label)
    # The step at which sparse attention's budget starts to apply.
    dense_step_count = sum(step.attention_is_dense for step in steps)
    if 0 < dense_step_count < len(steps):
        panels["loss"].axvline(dense_step_count + 0.5, color=_MUTED_INK, linewidth=0.75)
        panels["loss"].annotate(" attention turns sparse", (dense_step_count + 0.5, 0.97), xycoords=("data", "axes fraction"), va="top", color=_MUTED_INK, fontsize=9)
    panels["loss"].legend(frameon=False, labelcolor=_INK, title="Final value", title_fontsize=9, alignment="left")

    draw(panels["indexer"], lambda step: step.indexer_loss)
    draw(panels["balancing"], lambda step: step.load_balancing_loss)
    panels["rate"].plot([step.step for step in steps], [step.learning_rate for step in steps], color=_MUTED_INK, linewidth=1.5)
    draw(panels["speed"], lambda step: step.tokens_per_second)

    titles = {"loss": "Next-token loss", "indexer": "Indexer imitation loss", "balancing": "Router load-balancing loss", "rate": "Learning rate", "speed": "Tokens per second"}
    for name, title in titles.items():
        _style(panels[name], title)
        panels[name].set_xlabel("step", color=_MUTED_INK, fontsize=9)
    figure.savefig(path, dpi=100)
    return path
