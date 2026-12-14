"""Benchmark the 2D solver in fresh, single-process workers."""

import argparse
from collections import defaultdict
import csv
from functools import wraps
import json
import math
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from src.backends.threading_config import AVAILABLE_CPUS, configure_thread_environment


THREADS = [1, 2, 4, 8, 16, 32, 64, 100]
CASES = ("stationary", "rotating", "translating", "free", "none")
BACKENDS = ("numpy", "momentum", "full")


def make_solver(nx, ny, case, backend="numpy", threads=1, *, compact=False, kernels=None,
                pressure_backend="scipy", pressure_threads=None):
    from src.solver.boundary import BoundaryConfig
    from src.solver.grid import CartesianGrid, build_nonuniform_grid_metadata
    from src.solver.ibm import ImmersedBoundary
    from src.solver import FractionalStepSolver

    if compact:
        grid = CartesianGrid(nx, ny, lx=12, ly=8, x_min=-3, y_min=-4)
    else:
        metadata = build_nonuniform_grid_metadata(nx, ny, 40, 40, 2, 2, -10, -20,
                                                   -2, 12, -4, 4)
        grid = CartesianGrid.from_metadata(metadata)
    bc = BoundaryConfig("inflow", "outflow", "farfield", "farfield",
                        farfield_mode="neumann", outflow_speed=1)
    if backend != "numpy":
        from src.backends.openmp import OpenMPFractionalStepSolver, OpenMPImmersedBoundary, OpenMPKernels
        if kernels is None:
            kernels = OpenMPKernels(threads)
    ibm = ImmersedBoundary(grid) if backend != "full" else OpenMPImmersedBoundary(grid, kernels)
    if case == "stationary":
        ibm.add_circle(0, 0, 0.5)
    elif case == "rotating":
        ibm.add_constant_rotating_circle(0, 0, 0.5, omega=0.4)
    elif case == "translating":
        ibm.add_translating_circle(0, 0, 0.5, 0, 0.1, 0.081)
    elif case == "free":
        ibm.add_free_y_circle(0, 0, 0.5, initial_velocity_y=0.04, max_displacement=0.2,
                              free_theta=True, initial_angular_velocity=0.05)
    pressure_options = dict(pressure_backend=pressure_backend, pressure_threads=pressure_threads)
    solver = (FractionalStepSolver(grid, bc, 0.01, ibm, **pressure_options) if kernels is None else
              OpenMPFractionalStepSolver(grid, bc, 0.01, ibm, kernels=kernels, **pressure_options))
    solver.init_fields(initial_v_perturbation=0.02)
    return solver


class ComponentTimes:
    """Wall time per component with nested calls charged only once."""

    def __init__(self):
        self.seconds = defaultdict(float)
        self.stack = []

    def wrap(self, function, component):
        @wraps(function)
        def timed(*args, **kwargs):
            start = perf_counter()
            self.stack.append(0.0)
            try:
                return function(*args, **kwargs)
            finally:
                elapsed = perf_counter() - start
                self.seconds[component] += elapsed - self.stack.pop()
                if self.stack:
                    self.stack[-1] += elapsed
        return timed

    def patch(self, owner, name, component):
        return patch.object(owner, name, self.wrap(getattr(owner, name), component))


def peak_memory_mib():
    if sys.platform.startswith("linux"):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [
                (name, c.c_size_t) for name in (
                    "peak_working_set", "working_set", "peak_paged_pool", "paged_pool",
                    "peak_nonpaged_pool", "nonpaged_pool", "pagefile", "peak_pagefile",
                )
            ]

        process = c.windll.kernel32.GetCurrentProcess
        process.restype = w.HANDLE
        get_counters = c.windll.psapi.GetProcessMemoryInfo
        get_counters.argtypes = (w.HANDLE, c.POINTER(Counters), w.DWORD)
        counters = Counters(cb=c.sizeof(Counters))
        if get_counters(process(), c.byref(counters), counters.cb):
            return counters.peak_working_set / (1024 * 1024)
    return None


def run_worker(spec):
    from contextlib import ExitStack

    import numpy as np
    import scipy

    import src.solver.projection as flow

    kernels = None
    if spec["backend"] != "numpy":
        from src.backends.openmp import OpenMPKernels
        kernels = OpenMPKernels(spec["threads"])

    timers = ComponentTimes()
    start = perf_counter()
    solver = make_solver(spec["nx"], spec["ny"], spec["case"], spec["backend"],
                         spec["threads"], kernels=kernels,
                         pressure_backend=spec.get("pressure_backend", "scipy"),
                         pressure_threads=spec.get("pressure_threads"))
    init_time = perf_counter() - start
    setup_peak = peak_memory_mib()
    for _ in range(spec["warmup"]):
        solver.step(solver.suggest_dt(cfl_target=0.25))

    history = np.empty((spec["steps"], 3))
    with ExitStack() as patches:
        for owner, method, name in (
            (solver, "_advance_momentum", "momentum_s"),
            (solver, "_pressure_rhs", "pressure_rhs_s"),
            (solver._poisson, "solve", "pressure_solve_s"),
            (solver._poisson, "_solve_linear", "pressure_linear_s"),
            (solver, "_correct_fields", "field_correction_s"),
            (solver.ibm, "apply", "ibm_s"),
            (solver.ibm, "advance_free_y_circles", "ibm_s"),
            (solver, "suggest_dt", "cfl_s"),
            (flow, "apply_velocity_bc", "boundary_s"),
            (flow, "apply_pressure_bc", "boundary_s"),
            (flow, "apply_post_correction_bc", "boundary_s"),
        ):
            patches.enter_context(timers.patch(owner, method, name))
        start = perf_counter()
        for step in range(spec["steps"]):
            solver.step(solver.suggest_dt(cfl_target=0.25))
            history[step] = solver.t, 2 * solver.last_ibm_force_x, 2 * solver.last_ibm_force_y
        elapsed = perf_counter() - start
    peak = peak_memory_mib()
    timers.seconds["pressure_solve_s"] += timers.seconds["pressure_linear_s"]

    # Comparing artifacts and calculating diagnostics are outside the timer.
    grid = solver.grid
    divergence = solver.divergence()
    flux = np.dot(solver.u[-1] - solver.u[0], grid.dy_cells)
    flux += np.dot(solver.v[:, -1] - solver.v[:, 0], grid.dx_cells)
    fields = {"u": solver.u, "v": solver.v, "p": solver.p, "divergence": divergence,
              "time": history[:, 0], "cd": history[:, 1], "cl": history[:, 2],
              "net_flux": np.asarray(flux)}
    if not all(np.all(np.isfinite(field)) for field in fields.values()):
        raise FloatingPointError("benchmark produced non-finite results")
    if spec["save_reference"]:
        np.savez(spec["reference"], **fields)
    errors = {}
    with np.load(spec["reference"]) as reference:
        for name, field in fields.items():
            baseline = reference[name]
            error = float(np.max(np.abs(field - baseline)))
            errors[f"{name}_max_abs_error"] = error
            errors[f"{name}_scaled_error"] = error / max(1.0, float(np.max(np.abs(baseline))))
    pressure_fraction = timers.seconds["pressure_solve_s"] / elapsed
    pressure_stats = {}
    if "pressure_backend" in spec:
        poisson = solver._poisson
        rhs = divergence / solver.suggest_dt(cfl_target=0.25)
        pressure_stats = dict(
            relative_pressure_residual_inf=float(poisson.relative_residual(rhs, poisson.solve(rhs))),
            pressure_threads=poisson.threads, pressure_backend=poisson.backend,
            peak_through_setup_mib=setup_peak,
            pardiso_reported_peak_mib=poisson.reported_memory_mib,
        )
        poisson.close()
    result = dict(
        initialization_s=init_time, simulation_s=elapsed, peak_process_mib=peak,
        pressure_fraction=pressure_fraction, pressure_only_speedup_ceiling=1 / pressure_fraction,
        team_threads=getattr(getattr(solver, "kernels", None), "team_size", 1),
        numpy_version=np.__version__, scipy_version=scipy.__version__,
        dt_end=float(solver.t), final_net_flux=float(flux),
        final_divergence_inf=float(np.max(np.abs(divergence))),
        **solver._poisson.setup_seconds, **timers.seconds, **errors, **pressure_stats,
    )
    print(json.dumps(result, allow_nan=False))


def parse_grid(value):
    try:
        nx, ny = map(int, value.lower().split("x"))
        if nx < 8 or ny < 8 or ny % 2:
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError("use NXxNY with sizes >= 8 and an even NY") from None
    return nx, ny


def weak_grid(base, threads):
    return tuple(max(8, 2 * round(size * math.sqrt(threads) / 2)) for size in base)


def plot_results(rows, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for scale in ("strong", "weak"):
        groups = defaultdict(list)
        for row in rows:
            if row["scaling"] == scale and row["backend"] != "numpy":
                groups[row["case"], row["series"], row["backend"]].append(row)
        if not groups:
            continue
        fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
        metrics = ("simulation_s", "speedup_vs_numpy", "speedup_vs_same_grid_1t", "parallel_efficiency")
        labels = ("Time per run (s)", "Speedup vs. NumPy on the same grid",
                  "Speedup vs. native 1 thread on the same grid",
                  "Strong-scaling efficiency" if scale == "strong" else "Weak-scaling efficiency")
        for (case, series, backend), group in groups.items():
            for ax, metric, label in zip(axes.flat, metrics, labels):
                by_threads = defaultdict(list)
                for row in group:
                    by_threads[row["scaling_threads"]].append(row[metric])
                xs = sorted(by_threads)
                ax.plot(xs, [median(by_threads[x]) for x in xs], marker="o",
                        label=f"{case}, {series}, {backend}")
                ax.set_xscale("log", base=2)
                ax.set_xlabel("OpenMP threads")
                ax.set_ylabel(label)
                ax.grid(alpha=0.25)
        ticks = sorted({row["scaling_threads"] for group in groups.values() for row in group})
        for ax in axes.flat:
            ax.set_xticks(ticks)
            ax.set_xticklabels(ticks)
        axes[-1, -1].axhline(1.0, color="0.4", linestyle=":", linewidth=1)
        axes[-1, -1].legend(fontsize="small")
        fig.savefig(outdir / f"{scale}_scaling.png", dpi=150)
        plt.close(fig)


def benchmark(args):
    counts = sorted(set(args.threads) | {1})
    if AVAILABLE_CPUS and max(counts) > AVAILABLE_CPUS:
        raise ValueError(f"{max(counts)} requested threads exceeds the {AVAILABLE_CPUS} CPUs allocated")
    stages = tuple(dict.fromkeys(args.stages))
    scenarios = []
    if args.scaling in ("strong", "both"):
        for nx, ny in args.grids:
            scenarios.extend(("strong", f"{nx}x{ny}", nx, ny, threads) for threads in counts)
    if args.scaling in ("weak", "both"):
        for threads in counts:
            scenarios.append(("weak", "weak", *weak_grid(args.weak_base, threads), threads))
    args.outdir.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    script = str(Path(__file__).resolve())
    rows = []
    timings = {}
    with TemporaryDirectory(dir=args.outdir, prefix="references-") as temp:
        for case in args.cases:
            for scale, series, nx, ny, threads in scenarios:
                key = (case, nx, ny)
                reference = str(Path(temp) / f"{case}-{nx}x{ny}.npz")
                for backend, team in [("numpy", 1), *((stage, n) for stage in stages for n in {1, threads})]:
                    timing_key = (*key, backend, team)
                    if timing_key not in timings:
                        records = []
                        for repeat in range(args.repeats):
                            spec = dict(case=case, nx=nx, ny=ny, backend=backend, threads=team,
                                        steps=args.steps, warmup=args.warmup, reference=reference,
                                        save_reference=backend == "numpy" and repeat == 0)
                            print(f"{case} {nx}x{ny} {backend} {team} thread(s), "
                                  f"repeat {repeat + 1}/{args.repeats}", flush=True)
                            worker = subprocess.run(
                                [sys.executable, "-B", script, "--worker", json.dumps(spec)],
                                env={**env, "OMP_NUM_THREADS": str(team)}, text=True,
                                stdout=subprocess.PIPE, check=True,
                            )
                            records.append(json.loads(worker.stdout))
                        timings[timing_key] = records
                    if team == threads or backend == "numpy":
                        rows.extend(dict(scaling=scale, series=series, case=case, nx=nx, ny=ny,
                                         scaling_threads=threads, backend=backend, threads=team,
                                         steps=args.steps, repeat=repeat, **result)
                                    for repeat, result in enumerate(timings[timing_key], 1))
    for row in rows:
        key = row["case"], row["nx"], row["ny"]
        numpy_time = median(r["simulation_s"] for r in timings[(*key, "numpy", 1)])
        compiled_1t = timings[(*key, row["backend"], 1)]
        one_time = median(r["simulation_s"] for r in compiled_1t)
        pressure_1t = median(r["pressure_fraction"] for r in compiled_1t)
        elapsed = row["simulation_s"]
        team = row["threads"]
        row["speedup_vs_numpy"] = numpy_time / elapsed
        row["one_thread_compilation_gain"] = numpy_time / one_time
        row["speedup_vs_same_grid_1t"] = one_time / elapsed
        row["same_grid_numpy_median_s"] = numpy_time
        row["same_grid_1t_median_s"] = one_time
        row["amdahl_bound_from_same_grid_1t"] = 1 / (pressure_1t + (1 - pressure_1t) / team)
        efficiency = one_time / (elapsed * team)
        if row["scaling"] == "weak" and row["backend"] != "numpy":
            weak_reference = timings[(row["case"], *weak_grid(args.weak_base, 1), row["backend"], 1)]
            efficiency = median(r["simulation_s"] for r in weak_reference) / elapsed
        row["parallel_efficiency"] = efficiency if row["backend"] != "numpy" else None
        row["cells_per_scaling_thread"] = row["nx"] * row["ny"] / row["scaling_threads"]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (args.outdir / "scaling.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "host": platform.node(), "platform": platform.platform(), "available_cpus": AVAILABLE_CPUS,
        "processor": platform.processor(), "openmp_library": env.get("NS_OPENMP_LIBRARY"),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "environment": {k: v for k, v in env.items()
                        if k.startswith(("OMP_", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                         "BLIS_NUM_THREADS", "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK"))},
        "arguments": sys.argv[1:],
    }
    (args.outdir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if not args.no_plots:
        plot_results(rows, args.outdir)


def main():
    configure_thread_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", nargs="+", type=int, default=THREADS)
    parser.add_argument("--grids", nargs="+", type=parse_grid,
                        default=[(256, 512), (512, 1024), (768, 1536)])
    parser.add_argument("--weak-base", type=parse_grid, default=(128, 128))
    parser.add_argument("--scaling", choices=("strong", "weak", "both"), default="both")
    parser.add_argument("--cases", nargs="+", choices=CASES, default=["stationary", "translating"])
    parser.add_argument("--stages", nargs="+", choices=BACKENDS[1:], default=list(BACKENDS[1:]))
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--outdir", type=Path, default=Path("output/openmp_benchmark"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        spec = json.loads(args.worker)
        if spec.get("pressure_backend") == "pardiso":
            configure_thread_environment(pardiso=True)
        run_worker(spec)
    else:
        if min(args.threads) < 1 or args.steps < 1 or args.warmup < 0 or args.repeats < 1:
            parser.error("threads, steps and repeats must be positive, and warmup nonnegative")
        benchmark(args)


if __name__ == "__main__":
    main()
