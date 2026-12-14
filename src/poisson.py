"""Compatibility imports for src.solver.poisson."""

from src.solver.poisson import (
    _cell_index,
    _has_outflow_dirichlet,
    _is_pressure_dirichlet,
    _regularize_neumann_matrix,
    build_poisson_matrix,
    solve_poisson,
    PoissonSolver,
)
