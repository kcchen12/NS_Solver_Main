"""Benchmark multigrid prototypes without exposing them in the simulation CLI."""

import argparse
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.backends.threading_config import AVAILABLE_CPUS, configure_thread_environment


def interpolation(coords):
    """Linear interpolation at actual cell centers, retaining both endpoints."""
    import numpy as np
    from scipy.sparse import csr_matrix

    selected = np.unique(np.r_[np.arange(0, len(coords), 2), len(coords) - 1])
    coarse = coords[selected]
    right = np.clip(np.searchsorted(coarse, coords, side="right"), 1, len(coarse) - 1)
    left = right - 1
    t = (coords - coarse[left]) / (coarse[right] - coarse[left])
    rows = np.tile(np.arange(len(coords)), 2)
    P = csr_matrix((np.r_[1 - t, t], (rows, np.r_[left, right])),
                   shape=(len(coords), len(coarse)))
    P.eliminate_zeros()
    return P, selected


def geometric_preconditioner(matrix, grid, mask):
    """Coordinate-selected Galerkin hierarchy with symmetric Jacobi smoothing."""
    from scipy.sparse import kron
    from scipy.sparse.linalg import LinearOperator, factorized

    x, y = grid.xc, grid.yc
    levels = []
    coarse = matrix
    while coarse.shape[0] > 64 and min(len(x), len(y)) > 2:
        px, ix = interpolation(x)
        py, iy = interpolation(y)
        coarse_mask = mask[ix, :][:, iy]
        P = kron(py, px, format="csr")[mask.ravel(order="F")][:, coarse_mask.ravel(order="F")]
        restriction = P.T.tocsr()
        levels.append((coarse, P, restriction, (2 / 3) / coarse.diagonal()))
        coarse = (restriction @ coarse @ P).tocsr()
        x, y, mask = x[ix], y[iy], coarse_mask
    coarse_solve = factorized(coarse.tocsc())

    def cycle(rhs, level=0):
        if level == len(levels):
            return coarse_solve(rhs)
        A, P, R, inverse = levels[level]
        x = inverse * rhs
        x += inverse * (rhs - A @ x)
        x += P @ cycle(R @ (rhs - A @ x), level + 1)
        for _ in range(2):
            x += inverse * (rhs - A @ x)
        return x

    return LinearOperator(matrix.shape, matvec=cycle, dtype=matrix.dtype)


class NativeAMGCL:
    def __init__(self, matrix, library, threads, rtol):
        import ctypes as C
        import numpy as np

        self.lib = C.CDLL(str(Path(library).resolve()))
        index = np.ctypeslib.ndpointer(dtype=np.int32, flags=("C", "ALIGNED"))
        value = np.ctypeslib.ndpointer(dtype=np.float64, flags=("C", "ALIGNED"))
        self.lib.mg_create.argtypes = [C.c_int, index, index, value, C.c_int, C.c_double]
        self.lib.mg_create.restype = C.c_void_p
        self.lib.mg_free.argtypes = [C.c_void_p]
        self.lib.mg_free.restype = None
        self.lib.mg_solve.argtypes = [C.c_void_p, value, value, C.POINTER(C.c_double)]
        self.lib.mg_solve.restype = C.c_int
        if max(matrix.shape[0], matrix.nnz) > np.iinfo(np.int32).max:
            raise ValueError("AMGCL prototype requires 32-bit CSR indices")
        self.handle = self.lib.mg_create(matrix.shape[0], matrix.indptr.astype(np.int32, copy=False),
                                        matrix.indices.astype(np.int32, copy=False),
                                        matrix.data, threads, rtol)
        if not self.handle:
            raise RuntimeError("AMGCL failed to build its hierarchy")

    def solve(self, rhs, x):
        import ctypes as C
        reported = C.c_double()
        iterations = self.lib.mg_solve(self.handle, rhs, x, C.byref(reported))
        return iterations, reported.value

    def close(self):
        if self.handle:
            self.lib.mg_free(self.handle)
            self.handle = None


def iterative_factory(method, warm, library=None, threads=1, rtol=1e-12):
    import numpy as np
    from scipy.sparse import diags
    from scipy.sparse.linalg import cg
    from src.solver.poisson import (PoissonSolver, build_poisson_matrix,
                             _has_outflow_dirichlet, _regularize_neumann_matrix)

    class IterativePressure(PoissonSolver):
        def __init__(self, grid, bc, **_):
            self.grid, self.bc = grid, bc
            start = perf_counter()
            self._A, self._dirich_mask = build_poisson_matrix(grid, bc)
            self._regularised = not _has_outflow_dirichlet(bc)
            if self._regularised:
                self._A = _regularize_neumann_matrix(self._A)
            self.setup_seconds = {"pressure_assembly_s": perf_counter() - start}
            start = perf_counter()
            self.active = ~self._dirich_mask
            if self._regularised:
                self.active[0] = False
            area = (grid.dx_cells[:, None] * grid.dy_cells[None, :]).ravel(order="F")
            self.weights = -area[self.active]
            self.matrix = (diags(self.weights) @ self._A[self.active][:, self.active]).tocsr()
            self.matrix.sort_indices()
            self.setup_seconds["weighted_setup_s"] = perf_counter() - start
            self.previous = None
            self.iterations = []
            self.residuals = []
            start = perf_counter()
            if method == "amg":
                import pyamg
                np.random.seed(42)
                self.preconditioner = pyamg.smoothed_aggregation_solver(
                    self.matrix, symmetry="symmetric").aspreconditioner()
            elif method == "geometric":
                mask = self.active.reshape((grid.nx, grid.ny), order="F")
                self.preconditioner = geometric_preconditioner(self.matrix, grid, mask)
            else:
                self.native = NativeAMGCL(self.matrix, library, threads, rtol)
            self.setup_seconds["hierarchy_s"] = perf_counter() - start

        def solve(self, rhs, *, check_residual=True):
            b = self._prepare_rhs(rhs)
            active_rhs = self.weights * b[self.active]
            x0 = self.previous.copy() if warm and self.previous is not None else np.zeros_like(active_rhs)
            if method == "amgcl":
                x = x0
                count, reported = self.native.solve(active_rhs, x)
                if count < 0 or not np.isfinite(reported) or reported > 2 * rtol:
                    raise RuntimeError(f"AMGCL did not converge ({count=}, {reported=})")
            else:
                count = 0

                def tick(_):
                    nonlocal count
                    count += 1

                x, info = cg(self.matrix, active_rhs, x0=x0, M=self.preconditioner,
                             rtol=rtol, atol=0.0, maxiter=500, callback=tick)
                if info:
                    raise RuntimeError(f"{method} CG did not converge ({info=})")
            full = np.zeros_like(b)
            full[self.active] = x
            if check_residual:
                residual = float(np.linalg.norm(self._A @ full - b, np.inf) /
                                 max(1.0, np.linalg.norm(b, np.inf)))
                if not np.isfinite(residual) or residual > 5e-10:
                    raise RuntimeError(f"{method} original-system residual {residual:.3g} exceeded limit")
                self.residuals.append(residual)
            if warm:
                # The simulation applies explicit BCs to the returned array.
                self.previous = x
            self.iterations.append(count)
            return full.reshape((self.grid.nx, self.grid.ny), order="F")

        def close(self):
            if method == "amgcl":
                self.native.close()

    return IterativePressure


def make_experiment_solver(nx, ny, case, method, warm, flow_threads, pressure_threads,
                           library, *, compact=False):
    import src.solver.projection as flow
    from benchmarks.openmp import make_solver

    flow_backend = "full" if flow_threads > 0 else "numpy"
    if method in ("scipy", "pardiso"):
        return make_solver(nx, ny, case, flow_backend, flow_threads, compact=compact,
                           pressure_backend=method, pressure_threads=pressure_threads)
    factory = iterative_factory(method, warm, library, pressure_threads)
    with patch.object(flow, "PoissonSolver", factory):
        return make_solver(nx, ny, case, flow_backend, flow_threads, compact=compact)


def worker(spec):
    import numpy as np
    from benchmarks.openmp import peak_memory_mib

    phases = spec.copy()
    steps, warmup = phases.pop("steps"), phases.pop("warmup")
    start = perf_counter()
    solver = make_experiment_solver(**phases)
    initialization_s = perf_counter() - start
    poisson = solver._poisson
    try:
        solve = poisson.solve
        pressure_s = 0.0

        def timed(rhs):
            nonlocal pressure_s
            start = perf_counter()
            result = solve(rhs)
            pressure_s += perf_counter() - start
            return result

        for _ in range(warmup):
            solver.step(solver.suggest_dt(cfl_target=0.25))
        poisson.solve = timed
        start = perf_counter()
        for _ in range(steps):
            solver.step(solver.suggest_dt(cfl_target=0.25))
        total_s = perf_counter() - start
        counts = getattr(poisson, "iterations", [])[warmup:]
        residuals = getattr(poisson, "residuals", [])[warmup:]
        print(json.dumps(dict(**spec, initialization_s=initialization_s,
                              **poisson.setup_seconds, pressure_s=pressure_s, total_s=total_s,
                              peak_process_mib=peak_memory_mib(),
                              average_iterations=float(np.mean(counts)) if counts else None,
                              min_iterations=min(counts) if counts else None,
                              max_iterations=max(counts) if counts else None,
                              max_residual=max(residuals) if residuals else None), allow_nan=False))
    finally:
        poisson.close()


def launch(args):
    args.outdir.mkdir(parents=True, exist_ok=False)
    rows = []
    for nx, ny in args.grids:
        methods = [(m, False, args.pardiso_threads if m == "pardiso" else 1)
                   for m in args.methods if m in ("scipy", "pardiso")]
        for method in args.methods:
            if method in ("scipy", "pardiso"):
                continue
            for threads in args.native_threads if method == "amgcl" else [1]:
                methods.extend((method, warm, threads) for warm in (False, True))
        for repeat in range(1, args.repeats + 1):
            for method, warm, threads in methods:
                spec = dict(nx=nx, ny=ny, case="stationary", method=method, warm=warm,
                            flow_threads=args.flow_threads, pressure_threads=threads,
                            library=args.amgcl_library, steps=args.steps, warmup=args.warmup)
                print(f"{nx}x{ny} {method} pressure threads={threads} warm={warm} "
                      f"repeat {repeat}/{args.repeats}", flush=True)
                result = subprocess.run([sys.executable, "-B", __file__, "--worker", json.dumps(spec)],
                                        text=True, stdout=subprocess.PIPE, check=True)
                row = dict(repeat=repeat, **json.loads(result.stdout))
                rows.append(row)
                with (args.outdir / "samples.jsonl").open("a", encoding="utf-8") as output:
                    output.write(json.dumps(row) + "\n")
    metadata = dict(platform=platform.platform(), processor=platform.processor(),
                    available_cpus=AVAILABLE_CPUS, arguments=sys.argv[1:],
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    native_library=args.amgcl_library,
                    environment={k: v for k, v in os.environ.items()
                                 if k.startswith(("OMP_", "MKL_", "GOMP_", "OPENBLAS_"))})
    (args.outdir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    with (args.outdir / "timings.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", nargs="+", default=["128x256", "256x512"])
    parser.add_argument("--methods", nargs="+", choices=("scipy", "pardiso", "amg", "geometric", "amgcl"),
                        default=["scipy", "pardiso", "amg", "geometric"])
    parser.add_argument("--flow-threads", type=int, default=4, help="0 selects NumPy")
    parser.add_argument("--pardiso-threads", type=int, default=8)
    parser.add_argument("--native-threads", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--amgcl-library")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--outdir", type=Path, default=Path("output/experiments/multigrid"))
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    configure_thread_environment(pardiso=True)
    if args.worker is not None:
        worker(json.loads(args.worker))
    else:
        from benchmarks.openmp import parse_grid
        args.grids = [parse_grid(grid) for grid in args.grids]
        if "amgcl" in args.methods and not args.amgcl_library:
            parser.error("--amgcl-library is required for the amgcl experiment")
        if min(*args.native_threads, args.pardiso_threads, args.steps, args.repeats) < 1:
            parser.error("threads, steps, and repeat counts must be positive")
        if args.flow_threads < 0 or args.warmup < 0:
            parser.error("flow threads and warmup must be nonnegative")
        teams = [args.flow_threads]
        if "pardiso" in args.methods:
            teams.append(args.pardiso_threads)
        if "amgcl" in args.methods:
            teams.extend(args.native_threads)
        if AVAILABLE_CPUS and max(teams) > AVAILABLE_CPUS:
            parser.error(f"requested team exceeds the {AVAILABLE_CPUS} available CPUs")
        launch(args)


if __name__ == "__main__":
    main()
