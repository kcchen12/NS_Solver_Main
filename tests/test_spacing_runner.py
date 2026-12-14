"""Guard the spacing runner's targeted overwrite behavior."""

import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def runner(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / "studies/tandem_cylinders/run.py"
    spec = importlib.util.spec_from_file_location("spacing_runner", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "SUITE", tmp_path / "suite")
    return module


def test_overwrite_clears_only_selected_generated_folders(runner):
    selected = runner.SUITE / "output/spacing_02D"
    reports = runner.SUITE / "results/spacing_02D"
    other = runner.SUITE / "output/spacing_09D/simulation"
    other_reports = runner.SUITE / "results/spacing_09D"
    for directory in (selected / "simulation", reports, other, other_reports):
        directory.mkdir(parents=True)
        (directory / "saved.txt").write_text("old data")
    log = selected / "run.log"
    log.write_text("current log")
    runner.clear_run_outputs(selected)
    assert not (selected / "simulation").exists()
    assert not reports.exists()
    assert log.read_text() == "current log"
    assert (other / "saved.txt").read_text() == "old data"
    assert (other_reports / "saved.txt").read_text() == "old data"


def test_overwrite_rejects_directory_outside_case_outputs(runner, tmp_path):
    unrelated = tmp_path / "unrelated/spacing_02D"
    (unrelated / "simulation").mkdir(parents=True)
    with pytest.raises(ValueError, match="Unexpected run directory"):
        runner.clear_run_outputs(unrelated)
    assert (unrelated / "simulation").is_dir()
