"""One-thread experimental validation of a weighted active-block formulation."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.threading_config import configure_thread_environment

configure_thread_environment()

import json
import numpy as np
import pyamg
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, cg

from benchmarks.openmp import make_solver
from src.poisson import PoissonSolver
from src.boundary import BoundaryConfig


results = []
for nx, ny in ((128, 256), (256, 512)):
    solver = make_solver(nx, ny, "stationary")
    poisson = solver._poisson
    rhs_samples = []
    reference_solve = poisson.solve

    def collect(rhs):
        phi = reference_solve(rhs)
        rhs_samples.append((rhs.copy(), phi.copy()))
        return phi

    poisson.solve = collect
    for _ in range(3):
        solver.step(solver.suggest_dt(cfl_target=0.25))

    grid = solver.grid
    volume = (grid.dx_cells[:, None] * grid.dy_cells[None, :]).ravel(order="F")
    active = ~poisson._dirich_mask
    K = -diags(volume[active]) @ poisson._A[active][:, active]
    symmetry_defect = float(abs(K - K.T).max())
    assert symmetry_defect < 1e-12
    diagonal = K.diagonal()
    jacobi = LinearOperator(K.shape, matvec=lambda r: r / diagonal, dtype=K.dtype)
    start = perf_counter()
    np.random.seed(42)
    ml = pyamg.smoothed_aggregation_solver(K, symmetry="symmetric")
    setup = perf_counter() - start
    for preconditioner, M in (("jacobi", jacobi), ("amg", ml.aspreconditioner())):
        for sample, (rhs, reference) in enumerate(rhs_samples, 1):
            count = [0]

            def tick(_):
                count[0] += 1

            b = -volume[active] * poisson._prepare_rhs(rhs)[active]
            start = perf_counter()
            x, info = cg(K, b, M=M, rtol=1e-12, maxiter=700, callback=tick)
            elapsed = perf_counter() - start
            phi = np.zeros(nx * ny)
            phi[active] = x
            phi = phi.reshape((nx, ny), order="F")
            result = dict(nx=nx, ny=ny, preconditioner=preconditioner, sample=sample,
                          info=info, iterations=count[0], seconds=elapsed,
                          weighted_symmetry_defect=symmetry_defect,
                          original_residual=float(poisson.relative_residual(rhs, phi)),
                          pressure_abs_error=float(abs(phi - reference).max()),
                          amg_setup_s=setup if preconditioner == "amg" else None)
            results.append(result)
            print(json.dumps(result), flush=True)

    # The row-only all-Neumann pin also disappears from the active block.
    neumann = PoissonSolver(grid, BoundaryConfig("wall", "wall", "wall", "wall"))
    pinned_K = -diags(volume[1:]) @ neumann._A[1:, 1:]
    assert float(abs(pinned_K - pinned_K.T).max()) < 1e-12

destination = Path("output/experiments/iterative_pilot.json")
destination.parent.mkdir(parents=True, exist_ok=True)
destination.write_text(json.dumps(results, indent=2))
