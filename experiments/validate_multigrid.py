"""Run numerical acceptance checks for the pressure research harness."""

import argparse
import json
from pathlib import Path

from pressure_multigrid import iterative_factory, make_experiment_solver
from src.backends.threading_config import configure_thread_environment

configure_thread_environment(pardiso=True)

import numpy as np
from analysis.single.aerodynamics import _compute_coefficients, _compute_fourier_power_spectrum
from src.solver.boundary import BoundaryConfig
from src.solver.grid import CartesianGrid
from src.solver.poisson import PoissonSolver
from tests.test_openmp import _mass_metrics


def matrix_checks(method, library, threads):
    grids = (CartesianGrid(9, 10), CartesianGrid(
        9, 10, xf=np.linspace(0, 1, 10)**1.4, yf=np.linspace(0, 1, 11)**1.8))
    setups = [
        ("outflow", BoundaryConfig("inflow", "outflow", "wall", "wall")),
        ("farfield", BoundaryConfig("inflow", "wall", "farfield", "farfield",
                                    farfield_mode="dirichlet")),
        ("pinned-neumann", BoundaryConfig("wall", "wall", "wall", "wall")),
    ]
    rng = np.random.default_rng(13)
    rows = []
    for grid_name, grid in zip(("uniform", "stretched"), grids):
        for name, bc in setups:
            solver = iterative_factory(method, True, library, threads)(grid, bc)
            direct = PoissonSolver(grid, bc)
            try:
                A = solver.matrix.toarray()
                defect = float(np.max(np.abs(A - A.T)))
                np.testing.assert_allclose(A, A.T, rtol=1e-13, atol=1e-13)
                eigen_min = float(np.linalg.eigvalsh(A)[0])
                assert eigen_min > 0
                rhs = rng.standard_normal(grid.p_shape)
                phi = solver.solve(rhs)
                np.testing.assert_allclose(phi, direct.solve(rhs), rtol=2e-9, atol=2e-10)
                assert np.all(phi.ravel(order="F")[~solver.active] == 0)
                rows.append(dict(grid=grid_name, boundary=name, symmetry_defect=defect,
                                 minimum_eigenvalue=eigen_min, residual=solver.residuals[-1]))
            finally:
                solver.close()
    return rows


def trajectory_checks(method, library, threads, flow_threads):
    rows = []
    for case in ("stationary", "rotating", "translating", "free"):
        reference = make_experiment_solver(128, 128, case, "scipy", False, flow_threads, 1, None)
        solver = make_experiment_solver(128, 128, case, method, True, flow_threads, threads, library)
        try:
            loads_max = np.zeros(2)
            for _ in range(12):
                dt = reference.suggest_dt(cfl_target=0.25)
                np.testing.assert_allclose(solver.suggest_dt(cfl_target=0.25), dt, rtol=2e-9, atol=2e-10)
                reference.step(dt)
                solver.step(dt)
                expected = _compute_coefficients(reference.last_ibm_force_x, reference.last_ibm_force_y, 1, 1)
                loads = _compute_coefficients(solver.last_ibm_force_x, solver.last_ibm_force_y, 1, 1)
                np.testing.assert_allclose(loads, expected, rtol=2e-9, atol=2e-10)
                loads_max = np.maximum(loads_max, np.abs(np.subtract(loads, expected)))
            actual = [solver.u, solver.v, solver.p, solver.divergence()]
            expected = [reference.u, reference.v, reference.p, reference.divergence()]
            errors = {}
            for field, a, b in zip(("u", "v", "p", "divergence"), actual, expected):
                np.testing.assert_allclose(a, b, rtol=2e-9, atol=2e-10, err_msg=field)
                errors[f"{field}_max_error"] = float(np.max(np.abs(a - b)))
            mass, mass_ref = _mass_metrics(solver), _mass_metrics(reference)
            np.testing.assert_allclose(mass, mass_ref, rtol=2e-9, atol=2e-10)
            if case == "free":
                body = solver.ibm.free_y_circles[0]
                body_ref = reference.ibm.free_y_circles[0]
                np.testing.assert_allclose(body.center(), body_ref.center(), rtol=2e-9, atol=2e-10)
                np.testing.assert_allclose(body.velocity(), body_ref.velocity(), rtol=2e-9, atol=2e-10)
                np.testing.assert_allclose([body.body_angle_deg(), body.last_moment_z],
                                           [body_ref.body_angle_deg(), body_ref.last_moment_z],
                                           rtol=2e-9, atol=2e-10)
            rows.append(dict(case=case, **errors, drag_max_error=float(loads_max[0]),
                             lift_max_error=float(loads_max[1]), net_flux_error=abs(mass[0] - mass_ref[0]),
                             max_residual=max(solver._poisson.residuals)))
        finally:
            solver._poisson.close()
            reference._poisson.close()
    return rows


def convergence_check(method, library, threads, flow_threads):
    """Trace a real pressure RHS outside the performance measurements."""
    from scipy.sparse.linalg import cg

    reference = make_experiment_solver(128, 128, "stationary", "scipy", False, flow_threads, 1, None)
    trial = iterative_factory(method, True, library, threads)(reference.grid, reference.bc)
    poisson = reference._poisson
    solve = poisson.solve
    samples = []

    def capture(rhs):
        samples.append(rhs.copy())
        return solve(rhs)

    try:
        poisson.solve = capture
        for _ in range(5):
            reference.step(reference.suggest_dt(cfl_target=0.25))
        for rhs in samples[:-1]:
            trial.solve(rhs)
        b = trial.weights * trial._prepare_rhs(samples[-1])[trial.active]
        denominator = max(np.linalg.norm(b), np.finfo(float).tiny)
        rows = []
        for initial in ("zero", "previous"):
            x = np.zeros_like(b) if initial == "zero" else trial.previous.copy()
            residuals = [float(np.linalg.norm(b - trial.matrix @ x) / denominator)]
            if method == "amgcl":
                iterations, _ = trial.native.solve(b, x)
                assert iterations >= 0
                residuals.append(float(np.linalg.norm(b - trial.matrix @ x) / denominator))
            else:
                def record(vector):
                    residuals.append(float(np.linalg.norm(b - trial.matrix @ vector) / denominator))

                x, status = cg(trial.matrix, b, x0=x, M=trial.preconditioner,
                               rtol=1e-12, maxiter=500, callback=record)
                assert status == 0
                iterations = len(residuals) - 1
            assert residuals[-1] < 1.1e-12
            rows.append(dict(initial=initial, iterations=iterations, residuals=residuals))
        return rows
    finally:
        trial.close()
        poisson.close()


def wake(backend, library, threads, flow_threads):
    end, settled = 80.0, 45.0
    solver = make_experiment_solver(128, 128, "stationary", backend, True, flow_threads,
                                    threads, library, compact=True)
    series = []
    try:
        while solver.t < end:
            dt = min(solver.suggest_dt(cfl_target=0.35, dt_max=0.04), end - solver.t)
            solver.step(dt)
            drag, lift = _compute_coefficients(solver.last_ibm_force_x, solver.last_ibm_force_y, 1, 1)
            series.append((solver.t, drag, lift))
        t, cd, cl = np.asarray(series).T
        spectrum = _compute_fourier_power_spectrum(t, cl, settled, 0.07, 0.35, window="hann")
        assert spectrum is not None
        _, signal, frequencies, power = spectrum
        i = int(np.argmax(power))
        assert 0 < i < len(power) - 1
        assert frequencies[i] * (end - settled) >= 4
        assert np.std(signal) > 1e-3
        result = dict(method=backend, steps=len(t), strouhal=float(frequencies[i]),
                      bin_width=float(frequencies[1] - frequencies[0]),
                      drag_mean=float(np.mean(cd[t >= settled])), lift_std=float(np.std(signal)),
                      max_residual=max(getattr(solver._poisson, "residuals", []), default=None))
        print(json.dumps(result), flush=True)
        return result
    finally:
        solver._poisson.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("amg", "amgcl", "geometric"), default="amg")
    parser.add_argument("--library")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--flow-threads", type=int, default=4)
    parser.add_argument("--shedding", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.method == "amgcl" and not args.library:
        parser.error("--library is required for AMGCL")
    selected = (args.method, args.library, args.threads)
    report = dict(method=args.method, pressure_threads=args.threads, flow_threads=args.flow_threads,
                  matrix=matrix_checks(*selected), trajectories=trajectory_checks(*selected, args.flow_threads),
                  convergence=convergence_check(*selected, args.flow_threads))
    if args.shedding:
        reference = wake("scipy", None, 1, args.flow_threads)
        trial = wake(*selected, args.flow_threads)
        assert abs(reference["strouhal"] - trial["strouhal"]) <= reference["bin_width"] / 2
        np.testing.assert_allclose([trial["drag_mean"], trial["lift_std"]],
                                   [reference["drag_mean"], reference["lift_std"]], rtol=2e-5)
        report["wake"] = [reference, trial]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Passed {len(report['matrix'])} matrix and {len(report['trajectories'])} trajectory checks",
          flush=True)


if __name__ == "__main__":
    main()
