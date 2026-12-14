"""`uv run experiment`: parse arguments, run the surprise-feedback experiment, render its progress and its summary."""

import argparse
from dataclasses import fields

from rich.console import Console
from rich.markdown import Markdown
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from qwentorch.api.experiment import start_experiment
from qwentorch.data.experiment_store import PRIMARY_METRIC
from qwentorch.types.experiment import ExperimentConfigType, OverrideRecallTaskType, RunMeasurementType, RunStartedType


def main() -> None:
    description = "Train the model with and without surprise feedback on the override-recall task, and compare. RESEARCH.md says what is tested and how to read the result."
    parser = argparse.ArgumentParser(description=description)
    defaults = ExperimentConfigType()
    # Every setting of the experiment and of its task is a flag, such as --step-count 500 or --stacks linear.
    for field in fields(ExperimentConfigType):
        flag, default = f"--{field.name.replace('_', '-')}", getattr(defaults, field.name)
        if field.name in ("arms", "stacks"):
            parser.add_argument(flag, nargs="+", choices=default, default=default, metavar="NAME", help=f"any of {', '.join(default)} (default: all)")
        elif field.name == "seeds":
            parser.add_argument(flag, nargs="+", type=int, default=default, metavar="SEED", help=f"default: {' '.join(map(str, default))}")
        elif field.name != "task":
            parser.add_argument(flag, type=type(default), default=default, metavar="VALUE", help="default: %(default)s")
    task_fields = [field.name for field in fields(OverrideRecallTaskType)]
    for name in task_fields:
        default = getattr(defaults.task, name)
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(default), default=default, metavar="VALUE", help="default: %(default)s")
    settings = vars(parser.parse_args())
    console = Console()
    try:
        task = OverrideRecallTaskType(**{name: settings.pop(name) for name in task_fields})
        for name in ("arms", "stacks", "seeds"):
            settings[name] = tuple(settings[name])
        config = ExperimentConfigType(**settings, task=task)
        results_directory, events = start_experiment(config)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))

    run_count = len(config.stacks) * len(config.seeds) * len(config.arms)
    console.print(f"[bold]{results_directory.name}[/bold]  {run_count} runs of {config.step_count} steps")
    columns = (TextColumn("{task.description}"), MofNCompleteColumn(), BarColumn(), TextColumn("{task.fields[status]}"), TimeElapsedColumn(), TimeRemainingColumn())
    run_seconds: list[float] = []
    with Progress(*columns, console=console) as progress:
        bar = progress.add_task("run", total=config.step_count, status="")
        try:
            for event in events:
                if isinstance(event, RunStartedType):
                    progress.reset(bar, description=f"run {event.number}/{event.run_count}  {event.run.name}", status="")
                    added = f", {event.feedback_parameter_count:,} of them surprise feedback" if event.feedback_parameter_count else ""
                    progress.console.print(f"{event.run.name:<28}{event.parameter_count / 1e6:.1f}M parameters on {event.device}{added}")
                elif isinstance(event, RunMeasurementType):
                    run_seconds.append(event.seconds)
                    trained_length = event.evaluations["trained_length"]
                    remaining_minutes = (run_count - len(run_seconds)) * sum(run_seconds) / len(run_seconds) / 60
                    measured = f"repeat-exception loss {trained_length[PRIMARY_METRIC]:.3f}  accuracy {trained_length['repeat_exception_accuracy']:.1%}"
                    progress.console.print(f"{event.run.name:<28}{measured}  {event.seconds / 60:.1f} min, about {remaining_minutes:.0f} min to go")
                else:
                    progress.update(bar, completed=event.step, status=f"loss {event.next_token_loss:.3f}  {event.tokens_per_second:,.0f} tokens/s")
        except KeyboardInterrupt:
            progress.console.print("Stopped early. The summary covers the runs that finished.")
        finally:
            events.close()
    console.print(Markdown((results_directory / "summary.md").read_text()))
    console.print(f"results    {results_directory}")
