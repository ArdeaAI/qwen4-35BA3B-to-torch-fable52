"""`uv run train`: parse arguments, start a training run, render its progress."""

import argparse
from dataclasses import fields

from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from qwentorch.api.training import start_training
from qwentorch.types.training_config import TrainingConfigType


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-train a model on TinyStories and captioned shapes.")
    # Every training setting is a flag, such as --step-count 500.
    for field in fields(TrainingConfigType):
        parser.add_argument(f"--{field.name.replace('_', '-')}", type=field.type, default=field.default, metavar="VALUE", help="default: %(default)s")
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
