"""`uv run train`: parse arguments, start a training run, render its progress."""

import argparse
from dataclasses import fields
from typing import get_args

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from qwentorch.api.training import start_training
from qwentorch.types.training_config import TrainingConfigType, TrainingStageType


def main() -> None:
    # The stage is read first: it sets the other flags' defaults.
    stage_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    stage_help = "pretrain: stories and captioned shapes, from random weights; posttrain: conversations, from a run's weights (default: %(default)s)"
    stage_parser.add_argument("--stage", choices=get_args(TrainingStageType.__value__), default="pretrain", help=stage_help)
    defaults = TrainingConfigType.for_stage(stage_parser.parse_known_args()[0].stage)
    parser = argparse.ArgumentParser(description="Train a model: pre-train it on documents, or post-train a pre-trained run on conversations.", parents=[stage_parser])
    parser.add_argument("--starting-run", metavar="NAME", help="posttrain only: a directory name under models/ (default: the latest pre-trained run)")
    # Every other training setting is a flag too, such as --step-count 500.
    for field in fields(TrainingConfigType):
        if field.name not in ("stage", "starting_run"):
            parser.add_argument(f"--{field.name.replace('_', '-')}", type=field.type, default=getattr(defaults, field.name), metavar="VALUE", help="default: %(default)s")
    console = Console()
    try:
        config = TrainingConfigType(**vars(parser.parse_args()))
        with console.status("Preparing data and model"):
            run, steps = start_training(config)
    except ValueError as error:
        parser.error(str(error))

    console.print(f"[bold]{run.identity.name}[/bold]  {run.parameter_count / 1e6:.1f}M parameters on {run.device}")
    columns = (TextColumn("step"), MofNCompleteColumn(), BarColumn(), TextColumn("{task.fields[status]}"), TimeElapsedColumn(), TimeRemainingColumn())
    with Progress(*columns, console=console) as progress:
        task = progress.add_task("training", total=config.step_count, status="")
        try:
            for step in steps:
                progress.update(task, completed=step.step, status=f"loss {step.next_token_loss:.3f}  rate {step.learning_rate:.1e}  {step.tokens_per_second:,.0f} tokens/s")
                if step.validation_loss is not None:
                    progress.console.print(f"step {step.step:>6}  held-out loss {step.validation_loss:.3f}")
        except KeyboardInterrupt:
            progress.console.print("Stopped early.")
        finally:
            steps.close()
    console.print(f"snapshots  {run.snapshots_directory}\nresults    {run.results_directory}")
