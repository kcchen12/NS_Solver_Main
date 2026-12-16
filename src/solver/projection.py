"""
Fractional-step (projection) solver for the 2-D incompressible
Navier-Stokes equations.

Algorithm
---------
Given (uⁿ, vⁿ, pⁿ) advance one time step Δt:

1. **Intermediate velocity** — apply SSP-RK3 to the convection-diffusion
   operator *without* pressure:

       u* = uⁿ + Δt · RK3[ -(u·∇)u + ν ∇²u ]

   Boundary conditions are enforced after each RK sub-stage.
   IBM direct forcing is applied after each sub-stage (if bodies present).

2. **Pressure Poisson** — solve for the pressure correction φ:

       ∇²φ = ∇·u* / Δt

   with Neumann BCs (∂φ/∂n = 0) at solid/inflow/far-field faces and
   Dirichlet (φ = 0) at outflow faces.

3. **Velocity correction**:

       uⁿ⁺¹[i,j] = u*[i,j] − Δt · (φ[i,j] − φ[i-1,j]) / dx   (interior x-faces)
       vⁿ⁺¹[i,j] = v*[i,j] − Δt · (φ[i,j] − φ[i,j-1]) / dy   (interior y-faces)

4. **Pressure update**:

       pⁿ⁺¹ = pⁿ + φ

5. Apply boundary conditions to uⁿ⁺¹, vⁿ⁺¹.

Reference
---------
Kim & Moin (1985), "Application of a fractional-step method to
incompressible Navier-Stokes equations", J. Comput. Phys. 59, 308–323.
"""

import numpy as np

from src.solver.grid import CartesianGrid
from src.solver.boundary import BoundaryConfig, apply_velocity_bc, apply_pressure_bc, \
    apply_post_correction_bc
from src.solver.operators import rhs_u, rhs_v, divergence
from src.solver.poisson import PoissonSolver
from src.solver.rk3 import ssp_rk3_step
from src.solver.ibm import ImmersedBoundary


class FractionalStepSolver:
    """
    Incompressible Navier-Stokes solver using the fractional-step method
    with SSP-RK3 time integration and finite-volume spatial discretisation.

    Parameters
    ----------
    grid : CartesianGrid
    bc   : BoundaryConfig
    nu   : float
        Kinematic viscosity (ν = 1/Re for unit velocity/length scales).
    ibm  : ImmersedBoundary, optional
        Immersed-boundary object.  Pass ``None`` (default) for no solid body.
    """

    def __init__(self, grid: CartesianGrid, bc: BoundaryConfig,
                 nu: float,
                 ibm: ImmersedBoundary = None, *, pressure_backend="scipy",
                 pressure_threads=None):
        self.grid = grid
        self.bc = bc
        self.nu = nu
        self.ibm = ibm
        self._poisson = PoissonSolver(grid, bc, backend=pressure_backend,
                                      threads=pressure_threads)
        self._dxc = grid.dxc[:, np.newaxis]
        self._dyc = grid.dyc[np.newaxis, :]
        self._dx_cells = grid.dx_cells[:, np.newaxis]
        self._dy_cells = grid.dy_cells[np.newaxis, :]

        # Field arrays (initialised by caller via init_fields)
        self.u = grid.zeros_u()
        self.v = grid.zeros_v()
        self.p = grid.zeros_p()
        self.t = 0.0
        self.last_ibm_force_x = 0.0
        self.last_ibm_force_y = 0.0
        self.last_ibm_forcing_u = grid.zeros_u()
        self.last_ibm_forcing_v = grid.zeros_v()
        self.last_ibm_forcing_xc = grid.zeros_p()
        self.last_ibm_forcing_yc = grid.zeros_p()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def init_fields(self, u0: float = 1.0, v0: float = 0.0,
                    p0: float = 0.0,
                    initial_v_perturbation: float = 0.0) -> None:
        """Initialise all fields to uniform values.

        ``initial_v_perturbation`` adds a one-time offset to the interior
        y-velocity field before boundary conditions are enforced.
        """
        self.u[:] = u0
        self.v[:] = v0
        self.p[:] = p0
        if initial_v_perturbation != 0.0:
            self.v[:, 1:-1] += initial_v_perturbation
        # Enforce BCs on initial state
        apply_velocity_bc(self.u, self.v, self.grid, self.bc)
        if self.ibm is not None and self.ibm.has_solid:
            self.ibm.apply(self.u, self.v, time=0.0)
        self.t = 0.0
        self.last_ibm_force_x = 0.0
        self.last_ibm_force_y = 0.0
        self.last_ibm_forcing_u.fill(0.0)
        self.last_ibm_forcing_v.fill(0.0)
        self.last_ibm_forcing_xc.fill(0.0)
        self.last_ibm_forcing_yc.fill(0.0)

    # ------------------------------------------------------------------
    # Single time-step advance
    # ------------------------------------------------------------------

    def _advance_momentum(self, prepare, dt):
        def rhs(u, v):
            prepare(u, v)
            return (rhs_u(u, v, self.grid, self.bc, self.nu),
                    rhs_v(u, v, self.grid, self.bc, self.nu))

        return ssp_rk3_step(rhs, self.u, self.v, dt)

    def _pressure_rhs(self, u, v, dt):
        return divergence(u, v, self.grid) / dt

    def _correct_fields(self, u, v, phi, dt):
        u[1:-1, :] -= dt * (phi[1:, :] - phi[:-1, :]) / self._dxc
        v[:, 1:-1] -= dt * (phi[:, 1:] - phi[:, :-1]) / self._dyc
        self.p[:, :] = phi

    def step(self, dt: float) -> None:
        """
        Advance the solution by one time step *dt*.

        Modifies ``self.u``, ``self.v``, ``self.p``, ``self.t`` in-place.
        """
        grid = self.grid
        bc = self.bc
        self.last_ibm_force_x = 0.0
        self.last_ibm_force_y = 0.0
        self.last_ibm_forcing_u.fill(0.0)
        self.last_ibm_forcing_v.fill(0.0)
        self.last_ibm_forcing_xc.fill(0.0)
        self.last_ibm_forcing_yc.fill(0.0)

        # ----------------------------------------------------------------
        # Step 1 — SSP-RK3 for convection-diffusion (no pressure)
        # ----------------------------------------------------------------
        # Both momentum backends call prepare in Shu-Osher RHS order.
        stage_times = iter((self.t, self.t + dt, self.t + .5*dt))

        def prepare(u, v):
            apply_velocity_bc(u, v, grid, bc, dt=dt)
            if self.ibm is not None and self.ibm.has_solid:
                time = next(stage_times) if getattr(self.ibm, "airfoil", None) else self.t
                self.ibm.apply(u, v, time=time)

        u_star, v_star = self._advance_momentum(prepare, dt)

        # Apply BCs and IBM to the intermediate velocity
        apply_velocity_bc(u_star, v_star, grid, bc, dt=dt)
        if self.ibm is not None and self.ibm.has_solid:
            self.last_ibm_force_x, self.last_ibm_force_y = self.ibm.apply(
                u_star, v_star, dt=dt, time=self.t + dt
            )

        # ----------------------------------------------------------------
        # Step 2 — Solve pressure Poisson:  ∇²φ = ∇·u* / dt
        # ----------------------------------------------------------------
        rhs_poisson = self._pressure_rhs(u_star, v_star, dt)

        phi = self._poisson.solve(rhs_poisson)
        apply_pressure_bc(phi, grid, bc)

        # ----------------------------------------------------------------
        # Steps 3 and 4: velocity correction and pressure update
        # ----------------------------------------------------------------
        self._correct_fields(u_star, v_star, phi, dt)

        # ----------------------------------------------------------------
        # Step 5 — Apply only essential BCs to corrected velocity
        # (wall no-penetration + outflow; NOT inflow tangential v, which
        #  would override the pressure-corrected values)
        # ----------------------------------------------------------------
        apply_post_correction_bc(u_star, v_star, grid, bc, dt=dt)
        if self.ibm is not None and self.ibm.has_solid:
            (
                self.last_ibm_force_x,
                self.last_ibm_force_y,
                self.last_ibm_forcing_u,
                self.last_ibm_forcing_v,
            ) = self.ibm.apply(
                u_star,
                v_star,
                dt=dt,
                return_face_forcing=True,
                time=self.t + dt,
            )
            self.last_ibm_forcing_xc = 0.5 * (
                self.last_ibm_forcing_u[:-1, :] +
                self.last_ibm_forcing_u[1:, :]
            )
            self.last_ibm_forcing_yc = 0.5 * (
                self.last_ibm_forcing_v[:, :-1] +
                self.last_ibm_forcing_v[:, 1:]
            )
            self.ibm.advance_free_y_circles(dt, time=self.t + dt)
            self.ibm.apply(u_star, v_star, time=self.t + dt)

        self.u = u_star
        self.v = v_star
        self.t += dt

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def divergence(self) -> np.ndarray:
        """Return ∇·u at all cell centres (should be ≈ 0)."""
        return divergence(self.u, self.v, self.grid)

    def cfl(self, dt: float) -> float:
        """Return the maximum CFL number over all cell centres."""
        grid = self.grid
        # Interpolate u, v to cell centres for CFL estimate
        u_c = 0.5 * (self.u[:-1, :] + self.u[1:, :])
        v_c = 0.5 * (self.v[:, :-1] + self.v[:, 1:])
        cfl_x = np.max(np.abs(u_c) * dt / self._dx_cells)
        cfl_y = np.max(np.abs(v_c) * dt / self._dy_cells)
        return float(max(cfl_x, cfl_y))

    def suggest_dt(self, cfl_target: float = 0.5, dt_max: float = 0.1) -> float:
        """Suggest a stable time step based on convective CFL and diffusion."""
        grid = self.grid
        if not np.all(np.isfinite(self.u)) or not np.all(np.isfinite(self.v)):
            raise FloatingPointError("velocity field contains non-finite values")
        u_max = max(np.max(np.abs(self.u)), 1e-12)
        v_max = max(np.max(np.abs(self.v)), 1e-12)
        dt_conv = cfl_target * min(grid.dx_min / u_max, grid.dy_min / v_max)
        dt_diff = 0.5 * cfl_target / \
            (self.nu * (1.0 / grid.dx_min**2 + 1.0 / grid.dy_min**2))
        return min(dt_conv, dt_diff, dt_max)
