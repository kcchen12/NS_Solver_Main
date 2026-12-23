"""Full-only comparisons and mesh sensitivity for the closed airfoil."""
import os
from pathlib import Path
import numpy as np
import pytest

from analysis.single.naca import sample
from src.solver.simulation import simulate
from tests.test_naca import options, check_solution


@pytest.mark.parametrize("backend", ["openmp", "pardiso"])
def test_airfoil_backend(backend, monkeypatch, tmp_path):
    from src.openmp_solver import LIBRARY_PATH
    from src.pardiso import PardisoUnavailable, _load_runtime
    if backend == "openmp" and not LIBRARY_PATH.is_file():
        if os.environ.get("NACA_BACKEND") == "openmp":
            pytest.fail("requested OpenMP library missing")
        pytest.skip("optional OpenMP library missing")
    if backend == "pardiso":
        try:
            _load_runtime()
        except PardisoUnavailable as exc:
            pytest.skip(str(exc))
    solvers = []
    for mode in ("numpy", backend):
        args = options(monkeypatch, tmp_path/mode, "combined")
        args.airfoil_slot_amplitude = .025
        args.t_end = .05
        args.backend = "openmp" if mode == "openmp" else "numpy"
        args.pressure_backend = "pardiso" if mode == "pardiso" else "scipy"
        args.pressure_threads = 1
        solvers.append(simulate(args))
    a, b = solvers
    # Same tolerance as independent factorizations in test_pardiso.
    for key in ("u", "v", "p", "last_ibm_force_x", "last_ibm_force_y"):
        np.testing.assert_allclose(getattr(a, key), getattr(b, key), rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(a.ibm.airfoil_moment, b.ibm.airfoil_moment, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("fixed", [False, True])
def test_airfoil_mesh_sensitivity(monkeypatch, tmp_path, fixed):
    from src.solver.projection import FractionalStepSolver
    if fixed:
        # Same forty steps across meshes. A short last step can amplify
        # the residual left by direct forcing in the pressure RHS.
        original = FractionalStepSolver.step
        steps = []

        def record_step(solver, dt):
            steps.append(dt)
            original(solver, dt)

        monkeypatch.setattr(FractionalStepSolver, "step", record_step)
    rows = []
    for cells in (32, 48, 64):
        args = options(monkeypatch, tmp_path/str(cells), "stationary10")
        args.nx, args.ny = 3*cells, 2*cells
        args.t_end = .04
        if fixed:
            args.airfoil_max_dt = .001
            steps.clear()
        solver = simulate(args)
        if fixed:
            np.testing.assert_allclose(steps, np.full(40, .001), rtol=1e-12)
        loads = np.zeros(3)
        shear = []
        for side in ("upper", "lower"):
            data, part = sample(solver.grid, solver.ibm.airfoil, solver.t, side,
                                solver.u, solver.v, solver.p, solver.nu, args.inflow_u)
            loads += part
            shear.append(np.interp(.5, data["x_c"], data["Cf"]))
        rows.append([cells, *loads, *shear, *check_solution(solver)])
    assert np.isfinite(rows).all()
    filename = "mesh_fixed_dt.txt" if fixed else "mesh.txt"
    np.savetxt(Path(os.getenv("NACA_OUTPUT", tmp_path))/filename, rows,
               header="cells_per_chord Cd Cl Cm Cf_upper_mid Cf_lower_mid bulk_div IBM_div max_div")
