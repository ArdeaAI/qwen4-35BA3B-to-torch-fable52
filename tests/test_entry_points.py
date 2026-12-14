import tomllib
from importlib import import_module
from pathlib import Path

import pytest

PROJECT_SCRIPTS: dict[str, str] = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())["project"]["scripts"]


@pytest.mark.parametrize("script_name", ["app", "experiment", "prompt", "train"])
def test_script_target_resolves_to_callable(script_name: str) -> None:
    module_path, function_name = PROJECT_SCRIPTS[script_name].split(":")
    assert callable(getattr(import_module(module_path), function_name))
