"""Shared-interval power normalization and follow-up domain comparison checks."""

import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def analysis():
    path = (Path(__file__).resolve().parents[1]
            / "studies/tandem_cylinders/compare_results.py")
    spec = importlib.util.spec_from_file_location("followup_analysis", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_time_weighted_mean_interpolates_shared_boundaries(analysis):
    # Linear power P=t has mean 3 over [1,5] despite nonuniform samples.
    assert analysis.mean_over([0, 2, 6], [0, 2, 6], 1, 5) == pytest.approx(3)
    with pytest.raises(ValueError, match="outside saved"):
        analysis.mean_over([0, 2], [1, 1], 0, 3)


def test_normalization_uses_one_baseline_and_rejects_zero(analysis):
    run = dict(t=np.array([0, 1, 3]), upstream=np.array([2, 2, 2]),
               downstream=np.array([4, 4, 4]), total=np.array([6, 6, 6]))
    assert analysis.normalized_means(run, 2, 0, 3) == pytest.approx([1, 2, 3])
    with pytest.raises(ValueError, match="too small"):
        analysis.normalized_means(run, 0, 0, 3)


def saved_run(config_dir, run_dir, tandem=True, extended=False, rear_squared=3):
    config_dir.mkdir(parents=True)
    output = run_dir / "simulation"
    results = run_dir.parents[1] / "results" / run_dir.name
    output.mkdir(parents=True)
    results.mkdir(parents=True)
    values = dict(nx=618 if extended else 384, ny=512, x_min=-10,
                  x_max=100 if extended else 50, y_min=-20, y_max=20)
    core = dict(uniform_x_start=-2, uniform_x_end=40,
                uniform_y_start=-4, uniform_y_end=4)
    config_dir.joinpath("config.txt").write_text(
        "t_end = 100\n" + "\n".join(f"{key} = {value}" for key, value in values.items())
        + "\n" + "\n".join(f"grid_{key} = {value}" for key, value in core.items()))
    np.savez(output / "snap_100.0000.npz", t=100,
             meta_cylinder_downstream_enabled=tandem,
             meta_cylinder_free_y_damping=2,
             **{f"meta_{key}": value for key, value in values.items()})
    np.savez(results / "nonuniform_grid.npz", **core)
    if tandem:
        header = ("t,primary_velocity_y_squared,downstream_velocity_y_squared,"
                  "total_velocity_y_squared\n")
        rows = "".join(f"{t},2,{rear_squared},{2+rear_squared}\n" for t in (0, 25, 100))
        results.joinpath("tandem_y_velocity_squared.csv").write_text(header + rows)
    else:
        results.joinpath("y_velocity_squared.csv").write_text(
            "t,velocity_y_squared\n0,1\n25,1\n100,1\n")
    results.joinpath("aero.csv").write_text("t,c_l,c_d\n0,0,1\n50,1,2\n100,0,1\n")


def test_complete_analysis_produces_domain_and_dimensionless_comparisons(
        analysis, tmp_path, monkeypatch):
    suite = tmp_path / "suite"
    saved_run(suite / "configs/spacing_20D", suite / "output/spacing_20D")
    saved_run(suite / "configs/single_cylinder_outlet_50", suite / "output/single_cylinder_outlet_50", tandem=False)
    saved_run(suite / "configs/tandem_spacing_20D_outlet_100", suite / "output/tandem_spacing_20D_outlet_100",
              extended=True, rear_squared=4)
    monkeypatch.setattr(analysis, "SUITE", suite)
    monkeypatch.setattr(sys, "argv", ["compare_results.py"])
    analysis.main()
    output = suite / "comparisons"
    ratios = np.atleast_1d(np.genfromtxt(output / "normalized_power_vs_spacing.csv",
                                        delimiter=",", names=True))
    assert ratios["total_over_single"][0] == pytest.approx(5)
    assert ratios["single_mean_power"][0] == pytest.approx(2)
    assert (output / "spacing_20D_outlet_50_vs_100.png").stat().st_size > 1000
    assert (output / "normalized_power_vs_spacing.png").stat().st_size > 1000
    import csv
    with (output / "spacing_20D_outlet_50_vs_100.csv").open() as stream:
        rows = {row["metric"]: row for row in csv.DictReader(stream)}
    assert float(rows["mean_power_total"]["difference"]) == pytest.approx(2)
    assert float(rows["mean_power_total"]["relative_difference_percent"]) == pytest.approx(20)


def test_saved_domain_must_match_config(analysis, tmp_path):
    suite = tmp_path / "suite"
    config, run = suite / "configs/spacing_20D", suite / "output/spacing_20D"
    saved_run(config, run)
    path = config / "config.txt"
    path.write_text(path.read_text().replace("x_max = 50", "x_max = 100"))
    with pytest.raises(ValueError, match="saved x_max"):
        analysis.load_run(config, run)


def test_archived_histories_use_recorded_damping_and_require_matching_grid(analysis, tmp_path):
    config = tmp_path / "configs/spacing_20D"
    run = tmp_path / "output/spacing_20D"
    results = tmp_path / "results/spacing_20D"
    saved_run(config, run)
    (run / "simulation/snap_100.0000.npz").unlink()
    (config / "experimental_config.txt").write_text(
        "cylinder_downstream = true\ncylinder_free_y_damping = 99\n")
    (results / "aero_report.txt").write_text("Y damping (c)     : 2\n")
    np.savez(results / "nonuniform_grid.npz", nx=384, ny=512, x_min=-10, x_max=50,
             y_min=-20, y_max=20, uniform_x_start=-2, uniform_x_end=40,
             uniform_y_start=-4, uniform_y_end=4)
    with pytest.raises(ValueError, match="no snapshots"):
        analysis.load_run(config, run)
    history = analysis.load_run(config, run, histories_only=True)
    np.testing.assert_allclose(history["total"], 10)
    path = config / "config.txt"
    path.write_text(path.read_text().replace("x_max = 50", "x_max = 100"))
    with pytest.raises(ValueError, match="saved x_max"):
        analysis.load_run(config, run, histories_only=True)
