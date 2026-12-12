"""Regression checks against the original NumPy flow solver."""

import os

import numpy as np
import pytest

from analyze_aerodynamics import _compute_coefficients, _compute_fourier_power_spectrum
from benchmark_openmp import make_solver
from src.boundary import BoundaryConfig, apply_velocity_bc
from src.grid import CartesianGrid
from src.openmp_solver import AVAILABLE_CPUS, LIBRARY_PATH, OpenMPFractionalStepSolver
from src.solver import FractionalStepSolver


@pytest.fixture(scope="module", autouse=True)
def native_library():
    if not LIBRARY_PATH.is_file():
        if os.environ.get("NS_REQUIRE_OPENMP") == "1":
            pytest.fail("run python build_openmp.py before the OpenMP tests")
        pytest.skip("optional OpenMP library has not been built")


@pytest.fixture(scope="module")
def team():
    return min(4, AVAILABLE_CPUS or 1)


def _record_residuals(solver):
    poisson = solver._poisson
    original = poisson.solve
    residuals = []

    def solve(rhs):
        phi = original(rhs)
        b = rhs.ravel(order="F").copy()
        b[poisson._dirich_mask] = 0.0
        if poisson._regularised:
            b[0] = 0.0
        residual = poisson._A @ phi.ravel(order="F") - b
        residuals.append(np.linalg.norm(residual, np.inf) / max(1.0, np.linalg.norm(b, np.inf)))
        return phi

    poisson.solve = solve
    return residuals


def _mass_metrics(solver):
    grid = solver.grid
    divergence = solver.divergence()
    area = grid.dx_cells[:, None] * grid.dy_cells[None, :]
    boundary_flux = (np.dot(solver.u[-1] - solver.u[0], grid.dy_cells) +
                     np.dot(solver.v[:, -1] - solver.v[:, 0], grid.dx_cells))
    volume_flux = np.sum(divergence * area)
    np.testing.assert_allclose(volume_flux, boundary_flux, atol=2e-11, rtol=1e-10)
    return boundary_flux, np.sqrt(np.sum(divergence**2 * area) / np.sum(area))


@pytest.mark.parametrize("case", ["stationary", "rotating", "translating", "free"])
def test_solver_backends_agree(case, team):
    serial = make_solver(128, 128, case)
    one = make_solver(128, 128, case, "full", 1)
    parallel = make_solver(128, 128, case, "full", team)
    assert parallel.kernels.team_size == team
    runs = (serial, one, parallel)
    # Check residuals before the existing explicit pressure boundary pass.
    residuals = [_record_residuals(solver) for solver in runs]
    for _ in range(12):
        dt = serial.suggest_dt(cfl_target=0.25)
        for solver in runs:
            np.testing.assert_allclose(solver.suggest_dt(cfl_target=0.25), dt, rtol=1e-9, atol=1e-13)
            solver.step(dt)
        expected = _compute_coefficients(serial.last_ibm_force_x, serial.last_ibm_force_y, 1, 1)
        for solver in runs[1:]:
            coefficients = _compute_coefficients(solver.last_ibm_force_x, solver.last_ibm_force_y, 1, 1)
            np.testing.assert_allclose(coefficients, expected, rtol=2e-9, atol=2e-10)
    for solver in runs[1:]:
        for field in ("u", "v", "p", "last_ibm_forcing_u", "last_ibm_forcing_v",
                      "last_ibm_forcing_xc", "last_ibm_forcing_yc"):
            np.testing.assert_allclose(getattr(solver, field), getattr(serial, field),
                                       rtol=2e-9, atol=2e-10, err_msg=field)
        np.testing.assert_allclose(solver.divergence(), serial.divergence(), rtol=2e-9, atol=2e-10)
        np.testing.assert_allclose(_mass_metrics(solver), _mass_metrics(serial), rtol=2e-9, atol=2e-10)
        if case == "free":
            ref_state = serial.ibm.free_y_circles[0]
            state = solver.ibm.free_y_circles[0]
            np.testing.assert_allclose(state.center(), ref_state.center(), atol=2e-10)
            np.testing.assert_allclose(state.velocity(), ref_state.velocity(), atol=2e-10)
            np.testing.assert_allclose(
                [state.body_angle_deg(), state.last_moment_z],
                [ref_state.body_angle_deg(), ref_state.last_moment_z], atol=2e-10,
            )
    for series in residuals:
        assert max(series) < 5e-10
    np.testing.assert_allclose(residuals[1:], np.broadcast_to(residuals[0], (2, 12)), atol=5e-12)


@pytest.mark.parametrize("faces, options", [
    (("wall", "wall", "wall", "wall"), {"wall_slip_mode": "free-slip"}),
    (("inflow", "outflow", "farfield", "inflow"), {"outflow_mode": "zero-gradient"}),
    (("farfield", "wall", "outflow", "outflow"), {"farfield_mode": "neumann"}),
])
def test_stencils_boundary_order_and_restart_layout(faces, options, team):
    grid = CartesianGrid(18, 20, lx=5, ly=4)
    bc = BoundaryConfig(*faces, v_inf=0.04, **options)
    serial = FractionalStepSolver(grid, bc, 0.01)
    parallel = OpenMPFractionalStepSolver(grid, bc, 0.01, threads=team)
    rng = np.random.default_rng(12)
    for name, shape in (("u", grid.u_shape), ("v", grid.v_shape), ("p", grid.p_shape)):
        arr = rng.normal(0.2, 0.1, shape)
        setattr(serial, name, arr.copy())
        setattr(parallel, name, np.asfortranarray(arr))
    apply_velocity_bc(serial.u, serial.v, grid, bc)
    apply_velocity_bc(parallel.u, parallel.v, grid, bc)
    residuals = [_record_residuals(solver) for solver in (serial, parallel)]
    for _ in range(3):
        serial.step(0.002)
        parallel.step(0.002)
    assert max(map(max, residuals)) < 5e-10
    for name in ("u", "v", "p"):
        np.testing.assert_allclose(getattr(parallel, name), getattr(serial, name), rtol=2e-9, atol=2e-10)
    _mass_metrics(parallel)


def test_overlapping_moving_bodies_keep_serial_priority(team):
    serial = make_solver(128, 128, "translating")
    parallel = make_solver(128, 128, "translating", "full", team)
    for solver in (serial, parallel):
        solver.ibm.add_constant_rotating_circle(0.1, 0, 0.5, omega=0.6)
        solver.init_fields(initial_v_perturbation=0.02)
        solver.step(0.01)
    np.testing.assert_allclose(parallel.u, serial.u, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(parallel.v, serial.v, rtol=2e-9, atol=2e-10)
    np.testing.assert_allclose(parallel.last_ibm_forcing_u, serial.last_ibm_forcing_u, atol=2e-10)


@pytest.mark.skipif(os.environ.get("NS_OPENMP_SHEDDING") != "1",
                    reason="set NS_OPENMP_SHEDDING=1 for the long cylinder wake test")
def test_stationary_cylinder_strouhal(team):
    end, settled = 80.0, 45.0
    series = []
    for backend, threads in (("numpy", 1), ("full", team)):
        solver = make_solver(128, 128, "stationary", backend, threads, compact=True)
        times, lift = [], []
        while solver.t < end:
            dt = min(solver.suggest_dt(cfl_target=0.35, dt_max=0.04), end - solver.t)
            solver.step(dt)
            times.append(solver.t)
            lift.append(_compute_coefficients(solver.last_ibm_force_x,
                                               solver.last_ibm_force_y, 1, 1)[1])
        spectrum = _compute_fourier_power_spectrum(
            np.array(times), np.array(lift), settled, 0.07, 0.35, window="hann"
        )
        assert spectrum is not None
        _, signal, frequencies, power = spectrum
        peak = int(np.argmax(power))
        st = frequencies[peak]  # D = U = 1
        assert 0 < peak < len(power) - 1
        assert st * (end - settled) >= 4
        assert np.std(signal) > 1e-3
        series.append((st, frequencies[1] - frequencies[0]))
    assert series[1][0] == pytest.approx(series[0][0], abs=series[0][1] / 2)
