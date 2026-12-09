"""Run persistence: `YYYYMMDD_HHMMSS-slug` naming, snapshots under `./models`, metrics under `./results`."""

import json
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from qwentorch.types.run import RunIdentityType, StoredRunType, TrainingStepType
from qwentorch.types.training_config import TrainingConfigType

MODELS_DIRECTORY = Path("models")
RESULTS_DIRECTORY = Path("results")


def stored_runs(models_directory: Path = MODELS_DIRECTORY, results_directory: Path = RESULTS_DIRECTORY) -> list[StoredRunType]:
    """Every run that left a snapshot and its settings, earliest first: a run's name starts with the time it started."""
    runs = []
    for directory in sorted(models_directory.glob("*/")):
        snapshot_paths = tuple(sorted(directory.glob("step-*.pt")))
        run_results = results_directory / directory.name
        # Weights alone are no use: the settings say how the model was fed.
        if snapshot_paths and (run_results / "training_config.json").exists():
            runs.append(
                StoredRunType(
                    name=directory.name,
                    model_config_path=directory / "config.json",
                    snapshot_paths=snapshot_paths,
                    results_directory=run_results,
                    training_config=load_training_config(run_results),
                )
            )
    return runs


def load_training_config(results_directory: Path) -> TrainingConfigType:
    """Reads back the settings a run was trained with."""
    saved = json.loads((results_directory / "training_config.json").read_text())
    return TrainingConfigType(**saved | {"model_config_path": Path(saved["model_config_path"])})


def load_steps(results_directory: Path) -> list[TrainingStepType]:
    """Reads back the steps a run has recorded so far, in order."""
    return [TrainingStepType(**json.loads(line)) for line in (results_directory / "steps.jsonl").read_text().splitlines()]


def load_snapshot(model: nn.Module, path: Path) -> None:
    """Loads a snapshot into a model built from the same config. The weights arrive on the CPU, whichever device saved them.

    Raises:
        ValueError: The snapshot's tensors are not the model's, as when it was saved before the code gave the model a new part.
    """
    saved = torch.load(path, map_location="cpu", weights_only=True)
    shapes, saved_shapes = ({name: tensor.shape for name, tensor in tensors.items()} for tensors in (model.state_dict(), saved))
    if differing := sorted(name for name in shapes.keys() | saved_shapes.keys() if shapes.get(name) != saved_shapes.get(name)):
        raise ValueError(f"{path} does not fit the model. Tensors that differ: {len(differing)}, the first {differing[0]}")
    model.load_state_dict(saved)


class RunStore:
    """One run's files: its weights under `models/<run name>`, its measurements and figures under `results/<run name>`."""

    def __init__(self, run: RunIdentityType, models_directory: Path = MODELS_DIRECTORY, results_directory: Path = RESULTS_DIRECTORY) -> None:
        self.snapshots_directory = models_directory / run.name
        self.results_directory = results_directory / run.name
        # Both must be new: two runs never write into the same directory.
        self.snapshots_directory.mkdir(parents=True)
        self.results_directory.mkdir(parents=True)
        self._steps_path = self.results_directory / "steps.jsonl"

    def save_configs(self, model_config_json: str, training_config: TrainingConfigType) -> None:
        """Keeps what a snapshot needs to be rebuilt, and what the results need to be reproduced."""
        (self.snapshots_directory / "config.json").write_text(model_config_json)
        (self.results_directory / "training_config.json").write_text(json.dumps(asdict(training_config), indent=2, default=str))

    def record(self, step: TrainingStepType) -> None:
        with self._steps_path.open("a") as steps_file:
            steps_file.write(json.dumps(asdict(step)) + "\n")

    def steps(self) -> list[TrainingStepType]:
        return load_steps(self.results_directory)

    def save_snapshot(self, model: nn.Module, step: int) -> Path:
        """Saves the model's weights, under the same tensor names as the official checkpoint."""
        path = self.snapshots_directory / f"step-{step:07d}.pt"
        torch.save(model.state_dict(), path)
        return path
