"""
Pressure Poisson solver for the fractional-step method.

Problem statement
-----------------
After computing an intermediate velocity u* (divergence-free correction
not yet applied), we need to find the pressure correction phi such that:

    laplacian(phi) = div(u*) / dt

with boundary conditions:
    - dphi/dn = 0  (Neumann) at inflow, far-field, and solid-wall faces
    - phi = 0      (Dirichlet) at outflow faces

For purely Neumann systems (no outflow) the matrix is singular, so one
reference pressure value is pinned to zero.
"""

from time import perf_counter

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from src.solver.boundary import BCType, BoundaryConfig, FarfieldMode
from src.solver.grid import CartesianGrid


def _cell_index(i: int, j: int, nx: int) -> int:
    """Flat index of cell (i, j) in row-major order (j-major)."""
    return j * nx + i


def _has_outflow_dirichlet(bc: BoundaryConfig) -> bool:
    """True when any face imposes Dirichlet pressure."""
    farfield_dirichlet = str(bc.farfield_mode).lower() == FarfieldMode.DIRICHLET
    return any(
        t == BCType.OUTFLOW or (farfield_dirichlet and t == BCType.FARFIELD)
        for t in [bc.left, bc.right, bc.bottom, bc.top]
    )


def _is_pressure_dirichlet(face_type: str, bc: BoundaryConfig) -> bool:
    return face_type == BCType.OUTFLOW or (
        face_type == BCType.FARFIELD and
        str(bc.farfield_mode).lower() == FarfieldMode.DIRICHLET
    )


def _regularize_neumann_matrix(A: sp.csr_matrix) -> sp.csr_matrix:
    """Pin one pressure value so a purely Neumann system becomes solvable."""
    A_reg = A.tolil()
    A_reg[0, :] = 0.0
    A_reg[0, 0] = 1.0
    return A_reg.tocsr()


def build_poisson_matrix(grid: CartesianGrid, bc: BoundaryConfig):
    """
    Build the sparse Laplacian matrix A and a boolean mask ``dirich_mask``
    indicating Dirichlet cells (where phi = 0).

    Returns
    -------
    A : (nx*ny) x (nx*ny) CSR matrix
    dirich_mask : np.ndarray of bool, shape (nx*ny,)
        True where b must be overridden to 0 (Dirichlet BC).
    """
    nx, ny = grid.nx, grid.ny
    N = nx * ny

    rows, cols, vals = [], [], []
    dirich_mask = np.zeros(N, dtype=bool)

    def add(r: int, c: int, v: float) -> None:
        rows.append(r)
        cols.append(c)
        vals.append(v)

    dx_cells = grid.dx_cells
    dy_cells = grid.dy_cells
    dxc = grid.dxc
    dyc = grid.dyc

    for j in range(ny):
        for i in range(nx):
            idx = _cell_index(i, j, nx)

            dirich_left = (i == 0) and _is_pressure_dirichlet(bc.left, bc)
            dirich_right = (i == nx - 1) and _is_pressure_dirichlet(bc.right, bc)
            dirich_bottom = (j == 0) and _is_pressure_dirichlet(bc.bottom, bc)
            dirich_top = (j == ny - 1) and _is_pressure_dirichlet(bc.top, bc)

            if dirich_left or dirich_right or dirich_bottom or dirich_top:
                add(idx, idx, 1.0)
                dirich_mask[idx] = True
                continue

            diag = 0.0
            dxp = dx_cells[i]
            dyp = dy_cells[j]

            if i > 0:
                left_dirich = (i - 1 == 0) and _is_pressure_dirichlet(bc.left, bc)
                a_w = 1.0 / (dxp * dxc[i - 1])
                if not left_dirich:
                    add(idx, _cell_index(i - 1, j, nx), a_w)
                diag -= a_w

            if i < nx - 1:
                right_dirich = (i + 1 == nx - 1) and _is_pressure_dirichlet(bc.right, bc)
                a_e = 1.0 / (dxp * dxc[i])
                if not right_dirich:
                    add(idx, _cell_index(i + 1, j, nx), a_e)
                diag -= a_e

            if j > 0:
                bot_dirich = (j - 1 == 0) and _is_pressure_dirichlet(bc.bottom, bc)
                a_s = 1.0 / (dyp * dyc[j - 1])
                if not bot_dirich:
                    add(idx, _cell_index(i, j - 1, nx), a_s)
                diag -= a_s

            if j < ny - 1:
                top_dirich = (j + 1 == ny - 1) and _is_pressure_dirichlet(bc.top, bc)
                a_n = 1.0 / (dyp * dyc[j])
                if not top_dirich:
                    add(idx, _cell_index(i, j + 1, nx), a_n)
                diag -= a_n

            add(idx, idx, diag)

    A = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    return A, dirich_mask


def solve_poisson(
    rhs: np.ndarray,
    grid: CartesianGrid,
    bc: BoundaryConfig,
    A: sp.csr_matrix = None,
    dirich_mask: np.ndarray = None,
) -> np.ndarray:
    """
    Solve the pressure Poisson equation ``laplacian(phi) = rhs``.

    Returns
    -------
    phi : np.ndarray, shape (nx, ny)
    """
    nx, ny = grid.nx, grid.ny
    if rhs.shape != (nx, ny):
        raise ValueError(f"rhs must have shape {(nx, ny)}, got {rhs.shape}")

    if A is None:
        A, dirich_mask = build_poisson_matrix(grid, bc)

    b = rhs.ravel(order="F").copy()
    if dirich_mask is not None:
        b[dirich_mask] = 0.0

    if not _has_outflow_dirichlet(bc):
        A = _regularize_neumann_matrix(A)
        b[0] = 0.0

    phi_flat = spla.spsolve(A, b)
    return phi_flat.reshape((nx, ny), order="F")


class PoissonSolver:
    """
    Caching wrapper around :func:`solve_poisson`.

    Builds and factorizes the sparse matrix once so repeated solves are cheap.
    """

    def __init__(self, grid: CartesianGrid, bc: BoundaryConfig, *,
                 backend="scipy", threads=None):
        if backend not in ("scipy", "pardiso"):
            raise ValueError(f"unknown pressure backend: {backend!r}")
        self.grid = grid
        self.bc = bc
        self.backend = backend
        start = perf_counter()
        self._A, self._dirich_mask = build_poisson_matrix(grid, bc)

        if not _has_outflow_dirichlet(bc):
            self._A = _regularize_neumann_matrix(self._A)
            self._regularised = True
        else:
            self._regularised = False

        self.setup_seconds = {"pressure_assembly_s": perf_counter() - start}
        if backend == "pardiso":
            from src.backends.pardiso import PardisoFactor
            factor = PardisoFactor(self._A, threads)
            self._solve_linear = factor
            self.threads = factor.threads
            self.setup_seconds.update(pressure_analysis_s=factor.analysis_s,
                                      pressure_factor_s=factor.factor_s)
            self.reported_memory_mib = factor.reported_memory_mib
        else:
            start = perf_counter()
            self._solve_linear = spla.factorized(self._A.tocsc())
            self.setup_seconds["pressure_factor_s"] = perf_counter() - start
            self.threads = 1
            self.reported_memory_mib = None

    def _prepare_rhs(self, rhs):
        nx, ny = self.grid.nx, self.grid.ny
        if rhs.shape != (nx, ny):
            raise ValueError(f"rhs must have shape {(nx, ny)}, got {rhs.shape}")

        b = rhs.ravel(order="F").copy()
        b[self._dirich_mask] = 0.0
        if self._regularised:
            b[0] = 0.0
        return b

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Solve ``laplacian(phi) = rhs``, returning phi of shape (nx, ny)."""
        b = self._prepare_rhs(rhs)
        if self.backend == "pardiso":
            b = np.asarray(b, dtype=np.float64)
        return self._solve_linear(b).reshape((self.grid.nx, self.grid.ny), order="F")

    def relative_residual(self, rhs, phi):
        """Return the normalized infinity-norm residual before explicit BC writes."""
        b = self._prepare_rhs(rhs)
        residual = self._A @ phi.ravel(order="F") - b
        return np.linalg.norm(residual, np.inf) / max(1.0, np.linalg.norm(b, np.inf))

    def close(self):
        if self.backend == "pardiso":
            self._solve_linear.close()
