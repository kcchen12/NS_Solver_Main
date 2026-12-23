"""One isolated validation or timing repetition. Environment set by cylinder.py."""
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter as clock

import numpy as np

from benchmarks.openmp import ComponentTimes, peak_memory_mib
from experiments.pressure_multigrid import make_experiment_solver
import src.solver.projection as flow


def compare(reference, actual):
    if reference.shape != actual.shape or not np.isfinite(actual).all():
        raise ValueError("invalid field")
    delta = actual - reference
    norm = np.linalg.norm(reference)
    error = np.linalg.norm(delta)
    return dict(exact=np.array_equal(reference, actual),
                numerical=bool(np.allclose(reference, actual, atol=2e-10, rtol=2e-9)),
                max_abs=float(np.max(np.abs(delta))),
                relative_l2=float(error / norm) if norm else ("inf" if error else 0.0),
                reference_inf=float(np.max(np.abs(reference))))


def fields(s):
    return dict(u=s.u, v=s.v, p=s.p, divergence=s.divergence(),
                force=np.array([s.last_ibm_force_x, s.last_ibm_force_y]))


def check_matrix(p):
    a = p._A
    mask = p._dirich_mask.reshape(p.grid.nx, p.grid.ny, order="F")
    if p._regularised or mask[:-1].any() or not mask[-1].all():
        raise ValueError("expected grounded outlet only")
    if hasattr(p, "matrix"):
        k = p.matrix
        skew = abs(k - k.T).max()
        if skew > 1e-12 * abs(k).max() or k.diagonal().min() <= 0:
            raise ValueError("invalid weighted operator")
    h = sha256()
    for x in (a.indptr, a.indices, a.data, p._dirich_mask):
        h.update(x.tobytes())
    return h.hexdigest()


def validate(s, spec, root, dest):
    p = s._poisson
    reference = spec["backend"] == "numpy" and spec["method"] == "scipy"
    serial = dest if reference else root / spec["serial"]
    if reference:
        np.savez(dest / "initial.npz", u=s.u, v=s.v, p=s.p, xf=s.grid.xf, yf=s.grid.yf)
    restore(s, serial)
    errors = []
    residuals = []
    solve = p.solve

    def capture(rhs):
        phi = solve(rhs)
        residuals.append(float(p.relative_residual(rhs, phi)))
        if reference and len(residuals) == 1:
            np.savez(dest / "problem.npz", rhs=rhs, phi=phi)
        return phi

    p.solve = capture
    for step in range(1, spec["check_steps"] + 1):
        filename = f"{step}.npz"
        if reference:
            dt = s.suggest_dt(cfl_target=0.25)
        else:
            with np.load(serial / filename) as saved:
                dt = float(saved["dt"])
        s.step(dt)
        current = fields(s)
        if not all(np.isfinite(x).all() for x in current.values()):
            raise FloatingPointError("invalid step")
        if reference or (spec["flow"] == spec["pressure"] == 1):
            np.savez(dest / filename, dt=dt, **current)
        for label, path in spec["against"].items():
            with np.load(root / path / filename) as baseline:
                for key, value in current.items():
                    errors.append(dict(step=step, comparison=label, field=key,
                                       **compare(baseline[key], value)))
    with np.load(serial / "problem.npz") as problem:
        rhs = problem["rhs"]
        phi = solve(rhs)
        common = float(p.relative_residual(rhs, phi))
        errors.append(dict(step=1, comparison="fixed_rhs", field="raw_phi",
                           **compare(problem["phi"], phi)))
        if spec["flow"] == spec["pressure"] == 1:
            np.save(dest / "common.npy", phi)
        if "threads" in spec["against"]:
            one = np.load(root / spec["against"]["threads"] / "common.npy")
            errors.append(dict(step=1, comparison="threads", field="raw_phi", **compare(one, phi)))
    return dict(errors=errors, residuals=residuals, common_residual=common,
                iterations=getattr(p, "iterations", []))


def restore(s, serial):
    with np.load(serial / "initial.npz") as saved:
        if not (np.array_equal(saved["xf"], s.grid.xf) and np.array_equal(saved["yf"], s.grid.yf)):
            raise ValueError("inconsistent grid")
        for name in ("u", "v", "p"):
            getattr(s, name)[:] = saved[name]


def measure(s, spec, root):
    p = s._poisson
    serial = root / spec["serial"]
    restore(s, serial)
    with np.load(serial / "problem.npz") as problem:
        fixed = problem["rhs"]
    only = spec["mode"] == "pressure"
    timers = ComponentTimes()
    # Perform the same original-system check outside all backend timers.
    solver = partial(p.solve, check_residual=False) if hasattr(p, "iterations") else p.solve
    solve = timers.wrap(solver, "pressure_s")
    rows = []

    def capture(rhs):
        nonlocal raw, b, copy_s
        phi = solve(rhs)
        start = clock()
        raw = phi if only else phi.copy()
        b = rhs
        copy_s = clock() - start
        return phi

    raw = b = None
    with ExitStack() as stack:
        p.solve = capture
        for obj, method, name in (
            (s, "_advance_momentum", "rk_s" if spec["backend"] == "numpy" else "fused_momentum_s"),
            (flow, "rhs_u", "convection_diffusion_s"),
            (flow, "rhs_v", "convection_diffusion_s"),
            (s, "_pressure_rhs", "rhs_s"), (s, "_correct_fields", "correction_s"),
            (s.ibm, "apply", "ibm_force_s"), (s, "suggest_dt", "dt_s"),
            (flow, "apply_velocity_bc", "boundary_s"),
            (flow, "apply_pressure_bc", "boundary_s"),
            (flow, "apply_post_correction_bc", "boundary_s"),
        ):
            stack.enter_context(timers.patch(obj, method, name))
        warm = spec["warmup"]
        for i in range(warm + spec["steps"]):
            timers.seconds.clear()
            copy_s = 0
            start = clock()
            if only:
                capture(fixed)
                dt = None
            else:
                dt = s.suggest_dt(cfl_target=0.25)
                s.step(dt)
            elapsed = clock() - start - copy_s
            residual = float(p.relative_residual(b, raw))
            divergence = None if only else float(abs(s.divergence()).max())
            if not np.isfinite(residual) or residual > 5e-10 or (
                    not only and not np.isfinite(divergence)):
                raise RuntimeError(f"step {i+1} residual={residual}, divergence={divergence}")
            if i < warm and spec["study"] != "pilot":
                continue
            rows.append(dict(step=i+1, window="early" if i < warm else "measured",
                             dt=dt, total_s=elapsed, other_s=elapsed-sum(timers.seconds.values()),
                             residual=residual, divergence=divergence,
                             iterations=getattr(p, "iterations", [None])[-1],
                             converged=True, **timers.seconds))
    return dict(rows=rows)


def run(spec, root, dest):
    start = clock()
    n = spec["n"]
    s = make_experiment_solver(n, n, "stationary", spec["method"], False,
                               spec["flow"] if spec["backend"] == "omp" else 0,
                               spec["pressure"], spec["library"])
    setup = clock() - start
    p = s._poisson
    try:
        team = getattr(getattr(s, "kernels", None), "team_size", 1)
        if team != spec["flow"]:
            raise RuntimeError(f"actual flow team {team}")
        matrix = check_matrix(p)
        if spec["serial"] and matrix != json.loads((root / spec["serial"] / "result.json").read_text())["matrix"]:
            raise ValueError("matrix changed")
        metadata = dict(setup_s=setup, init_s=setup-sum(p.setup_seconds.values()),
                        **p.setup_seconds, team=team, matrix=matrix,
                        setup_mib=peak_memory_mib(), pardiso_mib=getattr(p, "reported_memory_mib", None))
        data = (validate(s, spec, root, dest) if spec["mode"] == "check"
                else measure(s, spec, root))
        return dict(**metadata, **data, peak_mib=peak_memory_mib())
    finally:
        p.close()


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    config = json.loads((directory / "spec.json").read_text())
    result = run(config, directory.parent, directory)
    start = clock()
    (directory / "result.json").write_text(json.dumps(result, allow_nan=False))
    (directory / "output_seconds.txt").write_text(str(clock()-start))
