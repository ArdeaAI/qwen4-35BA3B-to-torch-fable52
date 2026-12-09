from pathlib import Path

import pytest

from qwentorch.api.runs import find_run


def test_find_run_defaults_to_the_latest_and_knows_runs_by_name(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="no run has left a snapshot"):
        find_run()
    for run_name in ("20261209_120000-second", "20261208_120000-first"):
        Path("models", run_name).mkdir(parents=True)
        Path("models", run_name, "step-0000001.pt").touch()

    assert find_run().name == "20261209_120000-second"
    assert find_run("20261208_120000-first").name == "20261208_120000-first"
    with pytest.raises(ValueError, match="no run is named 'third': there is 20261208_120000-first, 20261209_120000-second"):
        find_run("third")
