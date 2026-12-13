"""Compare the optional oneMKL backend with the cached SciPy reference."""

import os
from unittest.mock import patch

import numpy as np
import pytest

from analyze_aerodynamics import _compute_coefficients, _compute_fourier_power_spectrum
from benchmark_openmp import make_solver
from src.boundary import BoundaryConfig
from src.grid import CartesianGrid
from src.openmp_solver import LIBRARY_PATH
from src.pardiso import PardisoUnavailable, _load_runtime
from src.poisson import PoissonSolver
from src.threading_config import AVAILABLE_CPUS
from tests.test_openmp import _mass_metrics, _record_residuals


@pytest.fixture(scope="module", autouse=True)
def mkl_runtime():
    try:
        _load_runtime()
    except PardisoUnavailable as exc:
        if os.environ.get("NS_REQUIRE_PARDISO") == "1":
            pytest.fail(str(exc))
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def team():
    return min(4, AVAILABLE_CPUS or 1, int(os.environ.get("OMP_THREAD_LIMIT", "4")))


@pytest.mark.parametrize("faces, mode", [
    (("inflow", "outflow", "wall", "wall"), "neumann"),
    (("inflow", "wall", "farfield", "farfield"), "dirichlet"),
    (("wall", "wall", "wall", "wall"), "neumann"),
])
def test_same_pressure_matrix_and_factor_reuse(faces, mode, team):
    faces_x = np.linspace(0, 1, 65) ** 1.3
    faces_y = np.linspace(0, 1, 65) ** 1.2
    grid = CartesianGrid(64, 64, xf=faces_x, yf=faces_y)
    bc = BoundaryConfig(*faces, farfield_mode=mode)
    scipy = PoissonSolver(grid, bc)
    pardiso = PoissonSolver(grid, bc, backend="pardiso", threads=team)
    rng = np.random.default_rng(14)
    try:
        assert (scipy._A != pardiso._A).nnz == 0
        previous = None
        factor = pardiso._solve_linear
        with patch.object(factor, "_phase", wraps=factor._phase) as phases:
            for _ in range(3):
                rhs = rng.standard_normal((grid.nx, grid.ny))
                phi = pardiso.solve(rhs)
                np.testing.assert_allclose(phi, scipy.solve(rhs), rtol=2e-9, atol=2e-10)
                assert pardiso.relative_residual(rhs, phi) < 5e-10
                if previous is not None:
                    assert not np.shares_memory(phi, previous)
                previous = phi
        assert [call.args[0] for call in phases.call_args_list] == [33, 33, 33]
    finally:
        pardiso.close()
    pardiso.close()
    with pytest.raises(RuntimeError, match="closed"):
        pardiso.solve(rhs)


@pytest.mark.parametrize("case", ["stationary", "rotating", "translating", "free"])
def test_coupled_pressure_backends(case, team):
    flow_backend = "full" if LIBRARY_PATH.is_file() else "numpy"
    for threads in sorted({1, team}):
        reference = make_solver(128, 128, case, flow_backend, team)
        solver = make_solver(128, 128, case, flow_backend, team,
                             pressure_backend="pardiso", pressure_threads=threads)
        residuals = _record_residuals(solver)
        try:
            for _ in range(12):
                dt = reference.suggest_dt(cfl_target=0.25)
                reference.step(dt)
                solver.step(dt)
                reference_loads = _compute_coefficients(reference.last_ibm_force_x,
                                                        reference.last_ibm_force_y, 1, 1)
                loads = _compute_coefficients(solver.last_ibm_force_x, solver.last_ibm_force_y, 1, 1)
                np.testing.assert_allclose(loads, reference_loads, rtol=2e-9, atol=2e-10)
            for name in ("u", "v", "p"):
                np.testing.assert_allclose(getattr(solver, name), getattr(reference, name),
                                           rtol=2e-9, atol=2e-10)
            np.testing.assert_allclose(solver.divergence(), reference.divergence(), atol=2e-10, rtol=2e-9)
            np.testing.assert_allclose(_mass_metrics(solver), _mass_metrics(reference), atol=2e-10, rtol=2e-9)
            assert max(residuals) < 5e-10
        finally:
            solver._poisson.close()


@pytest.mark.skipif(os.environ.get("NS_PARDISO_SHEDDING") != "1",
                    reason="set NS_PARDISO_SHEDDING=1 for the long wake comparison")
def test_pardiso_strouhal(team):
    end, settled = 80.0, 45.0
    flow_backend = "full" if LIBRARY_PATH.is_file() else "numpy"
    peaks = []
    for backend in ("scipy", "pardiso"):
        solver = make_solver(128, 128, "stationary", flow_backend, team, compact=True,
                             pressure_backend=backend, pressure_threads=team)
        times, lift = [], []
        try:
            while solver.t < end:
                dt = min(solver.suggest_dt(cfl_target=0.35, dt_max=0.04), end - solver.t)
                solver.step(dt)
                times.append(solver.t)
                lift.append(_compute_coefficients(solver.last_ibm_force_x,
                                                   solver.last_ibm_force_y, 1, 1)[1])
        finally:
            solver._poisson.close()
        spectrum = _compute_fourier_power_spectrum(
            np.array(times), np.array(lift), settled, 0.07, 0.35, window="hann"
        )
        assert spectrum is not None
        _, signal, frequencies, power = spectrum
        peak = int(np.argmax(power))
        assert 0 < peak < len(power) - 1
        assert frequencies[peak] * (end - settled) >= 4
        assert np.std(signal) > 1e-3
        peaks.append((frequencies[peak], frequencies[1] - frequencies[0]))
    print(f"Strouhal: SciPy {peaks[0][0]:.6f}, PARDISO {peaks[1][0]:.6f}, bin {peaks[0][1]:.6f}")
    assert peaks[1][0] == pytest.approx(peaks[0][0], abs=peaks[0][1] / 2)
