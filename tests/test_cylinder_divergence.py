import numpy as np
import pytest

from benchmarks.cylinder_divergence import regions, serial_history, trace_step
from benchmarks.openmp import make_solver


def test_trace_preserves_step_and_localizes_forcing():
    solver, baseline = [make_solver(128, 128, "stationary") for _ in range(2)]
    masks = regions(solver)
    np.testing.assert_array_equal(sum(m.astype(int) for m in masks.values()), 1)
    for _ in range(3):
        baseline.step(baseline.suggest_dt(cfl_target=0.25))
        rows = trace_step(solver, masks)
        for name in ("u", "v", "p", "last_ibm_force_x", "last_ibm_force_y", "t"):
            np.testing.assert_array_equal(getattr(solver, name), getattr(baseline, name))
        for row in rows:
            assert row["integrated_divergence"] == pytest.approx(row["net_flux"], abs=1e-12)
        stages = {r["stage"]: r for r in rows}
        assert abs(stages["velocity_bc"]["at_final_peak"]) < 1e-10
        assert stages["ibm_force"]["region"] == "interface"
        assert stages["final"]["delta_inf"] == 0
        assert stages["final"]["maximum"] == abs(baseline.divergence()).max()
        assert stages["final"]["interior_max"] < 1e-10


def test_serial_history_selects_serial_and_rejects_duplicates(tmp_path):
    path = tmp_path / "steps.csv"
    header = "mode,rep,nx,ny,status,step,divergence\n"
    sample = "serial,1,512,512,ok,1,2.5\n"
    path.write_text(header + sample + "coupled,1,512,512,ok,1,1.5\n")
    assert serial_history(path, 512)[1]["divergence"] == "2.5"
    with pytest.raises(ValueError):
        serial_history(path, 128)
    path.write_text(header + sample * 2)
    with pytest.raises(ValueError):
        serial_history(path, 512)
