import json
import sys

import pytest

from analysis.studies.power import reports
from main import parse_args
from studies.run import ROOT, execute, expand, study_lock
from src.configuration import tomllib


def test_case_selection_and_overrides(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["main.py", "--case", "tandem/spacing_03D", "--nx", "400"])
    args = parse_args()
    assert args.nx == 400 and args.cylinder_downstream_spacing_ratio == 3
    for flags in (["--case", "../configs/defaults"], ["--case", "reference", "--config", "config.txt"]):
        monkeypatch.setattr(sys, "argv", ["main.py", *flags])
        with pytest.raises(SystemExit):
            parse_args()


def test_body_sweep_and_unique_runs(tmp_path):
    study = tmp_path / "test.toml"
    study.write_text('cases=["tandem/spacing_03D"]\n[sweep]\n"fluid.re"=[80,100]\n'
                     '"bodies.downstream.geometry.cylinder_downstream_spacing_ratio"=[3,5]\n')
    plans = list(expand(study))
    assert len({entry["id"] for entry, _ in plans}) == 4
    assert plans[-1][1]["bodies"][1]["geometry"]["cylinder_downstream_spacing_ratio"] == 5
    assert len(list(expand(ROOT / "studies/spacing.toml"))) == 11


def test_execution_and_resume(tmp_path):
    study = ROOT / "studies/smoke.toml"
    first = execute(study, tmp_path)
    assert len(first["runs"]) == 2
    for run in first["runs"]:
        work = tmp_path / run["id"]
        assert run["status"] == "complete"
        assert any(work.glob("snap_*.npz"))
        assert json.loads((work / "run.json").read_text())["status"] == "complete"
        assert (work / "run.log").stat().st_size > 0
        assert tomllib.loads((work / "resolved_config.toml").read_text())["resolved"]["re"] == run["parameters"]["fluid.re"]
    results = list(reports(tmp_path))
    assert len(results) == 2
    assert all("Total mean power" in "\n".join(lines) for _, lines in results)
    assert execute(study, tmp_path, resume=True) == first
    with study_lock(tmp_path / ".study.lock"), pytest.raises(OSError):
        execute(study, tmp_path, resume=True)
    # Simulate interruption before the final save, retaining the preceding checkpoint.
    first["runs"][0]["status"] = "running"
    work = tmp_path / first["runs"][0]["id"]
    snapshots = sorted(work.glob("snap_*.npz"))
    assert len(snapshots) > 1
    snapshots[-1].unlink()
    (tmp_path / "manifest.json").write_text(json.dumps(first))
    restarted = execute(study, tmp_path, resume=True)
    assert len(restarted["runs"][0]["attempts"]) == 2
    assert len(restarted["runs"][1]["attempts"]) == 1
    assert len(list(work.glob("resolved_config*.toml"))) == 2
    assert snapshots[-1].is_file()
    with pytest.raises(ValueError, match="inputs changed"):
        execute(ROOT / "studies/spacing.toml", tmp_path, resume=True)
