"""Small functional checks only."""
import csv
import json
from types import SimpleNamespace
import os
import subprocess
import sys

import numpy as np
import pytest

from benchmarks.cylinder import COUNTS, plan
from benchmarks.cylinder_report import aggregate, report
from benchmarks.cylinder_worker import compare, check_matrix
from benchmarks.openmp import make_solver
from src.solver.grid import build_nonuniform_grid_metadata


def jobs(study):
    return plan(SimpleNamespace(study=study, grid=512, base=64, methods=["amgcl", "geometric"],
                                repeats=3, threads=COUNTS))


def test_plans():
    strong = jobs("strong")
    for job in strong.values():
        assert job["n"] == 512
        if job["method"] in ("geometric", "scipy"):
            assert job["pressure"] == 1
        if job["mode"] == "fixed":
            assert job["flow"] == 1
            assert job["pressure"] == job["t"]
        if job["mode"] == "check":
            assert set(job["against"].values()) <= strong.keys()
        else:
            assert job["gate"] in strong
    weak = [j for j in jobs("weak").values() if j["mode"] == "weak" and j["method"] == "amgcl"]
    assert len(weak) == 3*len(COUNTS)
    for j in weak[::3]:
        assert j["pressure"] == j["flow"] == j["t"]
        n = j["n"]
        assert n*n/j["t"] == pytest.approx(4096, rel=.012)
        build_nonuniform_grid_metadata(n, n, 40, 40, 2, 2, -10, -20, -2, 12, -4, 4)


def test_comparison():
    zero = np.zeros(3)
    assert compare(zero, zero)["relative_l2"] == 0
    tiny = compare(zero, zero + 1e-15)
    assert not tiny["exact"] and tiny["numerical"] and tiny["relative_l2"] == "inf"
    assert compare(zero+2, zero+1)["relative_l2"] == .5
    assert not compare(zero, zero+1)["numerical"]


def test_pressure_operator():
    s = make_solver(64, 64, "stationary")
    check_matrix(s._poisson)
    assert (s._poisson._A != s._poisson._A.T).nnz
    assert s.nu == .01
    assert (s.grid.x_min, s.grid.x_max, s.grid.y_min, s.grid.y_max) == (-10, 30, -20, 20)


def test_baselines_and_failed_repeat():
    def series(mode, t, times):
        return [dict(mode=mode, t=t, method="scipy", n=64, backend="numpy" if mode=="serial" else "omp",
                     flow=t, pressure=1, total_s=x, pressure_s=x/2, parts=[], max_residual=0,
                     peak_mib=1, status="ok") for x in times]
    samples = series("serial", 1, [12]*3) + series("coupled", 1, [5,6,30])
    samples += series("coupled", 2, [4]*3)
    _, one, two = aggregate(samples, 3)
    assert one["mad_total_s"] == 1 and one["total_s"] == 6
    assert two["speedup"] == 1.5 and two["efficiency"] == .75 and two["vs_serial"] == 3
    samples[4]["status"] = "failed"
    assert aggregate(samples, 3)[2]["baseline"] == "missing"
    assert aggregate(samples[:-1], 3)[2]["status"] == "incomplete"
    weak = series("weak", 1, [5]*3) + series("weak", 2, [10]*3)
    for r in weak[3:]:
        r["n"] = 90
    assert aggregate(weak, 3)[1]["weak_efficiency"] == .5


def test_resume(tmp_path):
    root = tmp_path / "smoke"
    cmd = [sys.executable, "-m", "benchmarks.cylinder", "smoke", "--methods", "scipy",
           "--threads", "1", "--out", str(root), "--checks-only"]
    env = dict(os.environ, NS_OPENMP_LIBRARY=str(tmp_path / "absent"))
    subprocess.run(cmd, check=True, env=env)
    marker = root / "64-scipy-numpy-1-1.json"
    first = json.loads(marker.read_text())
    assert first["exact"]
    raw = root / first["path"] / "result.json"
    before = raw.stat().st_mtime_ns
    reports = root / "reports"
    assert {p.stem for p in reports.glob("*.csv")} == {
        "grids", "status", "accuracy", "steps", "repetitions", "summary"}
    assert (reports / "report_seconds.txt").is_file()
    assert not list(root.glob("*.csv"))
    reports.rename(root / "saved-reports")
    subprocess.run(cmd + ["--resume"], check=True, env=env)
    assert json.loads(marker.read_text()) == first
    assert raw.stat().st_mtime_ns == before
    with (reports / "status.csv").open() as f:
        assert {"missing", "ok", "unavailable"} <= {r["status"] for r in csv.DictReader(f)}
    assert subprocess.run(cmd + ["--resume", "--steps", "3"], env=env).returncode


def test_rebuild_plots_from_study_root(tmp_path):
    root = tmp_path / "study"
    cmd = [sys.executable, "-m", "benchmarks.cylinder", "smoke", "--methods", "scipy",
           "--threads", "1", "--out", str(root)]
    env = dict(os.environ, NS_OPENMP_LIBRARY=str(tmp_path / "absent"))
    # Missing OpenMP blocks coupled timing but leaves valid pressure samples.
    def run_partial(*args):
        run = subprocess.run(cmd + list(args), env=env, capture_output=True, text=True)
        assert run.returncode == 1
        assert str(root / "reports" / "status.csv") in run.stderr

    run_partial()
    marker = root / "pressure-64-scipy-numpy-1-1-1.json"
    raw = root / json.loads(marker.read_text())["path"] / "result.json"
    original = raw.stat().st_mtime_ns
    reports = report(root)
    plot = reports / "pressure.png"
    assert plot.read_bytes().startswith(b"\x89PNG")
    assert not list(root.glob("*.png"))
    plot.write_bytes(b"stale")
    run_partial("--resume")
    assert plot.read_bytes().startswith(b"\x89PNG")
    assert raw.stat().st_mtime_ns == original
    assert not (reports / "reports").exists()
