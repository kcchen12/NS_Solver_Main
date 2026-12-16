"""Initialize fields and drive the fractional-step time loop."""

import os

import numpy as np

from src.backends.flow import select_backend
from src.configuration.cli import _normalize_bc_type, _normalize_farfield_mode
from src.geometry.setup import _kinematic_viscosity, configure_bodies
from src.io_utils import load_snapshot, save_snapshot
from src.solver.boundary import BCType, BoundaryConfig
from src.solver.checkpoints import (
    _monitor_y_velocity_squared,
    _resolve_resume_snapshot,
    _snapshot_extra_fields,
    _snapshot_metadata,
)
from src.solver.parallel import ParallelDecomposition
from src.solver.runtime_grid import get_runtime_grid


def simulate(args, grid=None, grid_loaded_from_file=False, *, on_complete=None):
    # ------------------------------------------------------------------
    # MPI setup
    # ------------------------------------------------------------------
    decomp = ParallelDecomposition(args.ny)
    rank = decomp.rank
    is_root = rank == 0
    backend = select_backend(args, decomp.size)
    pressure_backend = getattr(args, "pressure_backend", "scipy")

    if is_root and args.verbose:
        print("=" * 60)
        print("  2-D Incompressible Navier-Stokes Solver")
        print("=" * 60)
        print(f"  Config file   : {args.config}")
        print(
            "  Experiment cfg: "
            f"{'enabled' if args.experimental_config_enabled else 'ignored'} "
            f"({args.experiment_config})"
        )
        print(f"  Grid          : {args.nx} x {args.ny}")
        print(f"  Grid type     : {args.grid_type}")
        if args.grid_type == "nonuniform":
            print("  Grid mode     : center-uniform")
        print(
            "  Domain        : "
            f"x=[{args.x_min}, {args.x_max}] (Lx={args.lx}), "
            f"y=[{args.y_min}, {args.y_max}] (Ly={args.ly})"
        )
        if args.y_truncation_enabled:
            print(
                "  Y truncation  : "
                f"dropped {args.y_truncation_cells_each_end} cells from "
                "bottom and top "
                f"(source ny={args.source_ny_before_y_truncation}, "
                f"source y=[{args.source_y_min_before_y_truncation}, "
                f"{args.source_y_max_before_y_truncation}])"
            )
        print(f"  Reynolds no.  : {args.re}")
        print(f"  End time      : {args.t_end}")
        if backend.kernels is None:
            print(f"  MPI ranks     : {decomp.size}")
        else:
            print(f"  OpenMP threads: {backend.kernels.team_size} ({backend.stage})")
        print(f"  IBM cylinder  : {args.cylinder}")
        print(
            f"  Grid source   : {'pre-generated file' if grid_loaded_from_file else 'generated at startup'}")
        print("=" * 60)

    # ------------------------------------------------------------------
    # Grid
    # ------------------------------------------------------------------
    if grid is None:
        grid, grid_loaded_from_file = get_runtime_grid(args)

    # ------------------------------------------------------------------
    # Boundary conditions (fully configurable from config/CLI)
    # ------------------------------------------------------------------
    bc_left = _normalize_bc_type(args.bc_left, BCType.INFLOW)
    bc_right = _normalize_bc_type(args.bc_right, BCType.OUTFLOW)
    bc_bottom = _normalize_bc_type(args.bc_bottom, BCType.WALL)
    bc_top = _normalize_bc_type(args.bc_top, BCType.WALL)

    bc = BoundaryConfig(
        left=bc_left,
        right=bc_right,
        bottom=bc_bottom,
        top=bc_top,
        u_inf=args.inflow_u,
        v_inf=args.inflow_v,
        w_inf=args.inflow_w,
        wall_slip_mode=str(args.wall_slip_mode).strip().lower(),
        wall_penetration=bool(args.wall_penetration),
        wall_normal_velocity=args.wall_normal_velocity,
        farfield_mode=_normalize_farfield_mode(args.farfield_mode),
        outflow_mode=str(args.outflow_mode).strip().lower(),
        outflow_speed=args.outflow_speed,
    )

    # ------------------------------------------------------------------
    # Immersed boundary (optional cylinder)
    # ------------------------------------------------------------------
    ibm = backend.boundary(grid)
    r = configure_bodies(ibm, args, is_root)

    # Solver
    # ------------------------------------------------------------------
    nu = _kinematic_viscosity(args, bc.u_inf, r)

    if is_root and args.verbose and args.cylinder and args.re_is_cylinder_based and r is not None:
        if getattr(ibm, "airfoil", None):
            print(f"  Re_c={args.re} with c={ibm.airfoil.chord:.4f} -> nu={nu:.6g}")
        else:
            print(f"  Re interpretation: Re_D={args.re} with D={2*r:.4f} -> nu={nu:.6g}")

    initial_v_perturbation = 0.01 * \
        args.initial_v_perturbation_percent * bc.u_inf
    solver = backend.solver(grid, bc, nu, ibm, args)
    if is_root and args.verbose:
        print(f"  Pressure solve: {pressure_backend} ({solver._poisson.threads} thread(s))")
    solver.init_fields(
        u0=bc.u_inf,
        v0=bc.v_inf,
        initial_v_perturbation=initial_v_perturbation,
    )
    if is_root and args.verbose and args.initial_v_perturbation_percent != 0.0:
        print(
            "  Initial v perturbation: "
            f"{args.initial_v_perturbation_percent:.3g}% of inflow_u "
            f"-> dv={initial_v_perturbation:.6g}"
        )

    resume_snapshot = _resolve_resume_snapshot(args)
    if resume_snapshot is not None:
        u_restart, v_restart, p_restart, t_restart, resume_metadata = load_snapshot(
            resume_snapshot, fmt="numpy"
        )
        expected_shapes = {
            "u": solver.u.shape,
            "v": solver.v.shape,
            "p": solver.p.shape,
        }
        found_shapes = {
            "u": u_restart.shape,
            "v": v_restart.shape,
            "p": p_restart.shape,
        }
        if found_shapes != expected_shapes:
            raise ValueError(
                "Resume snapshot field shapes do not match this run: "
                f"expected={expected_shapes}, found={found_shapes}"
            )
        solver.u[:, :] = u_restart
        solver.v[:, :] = v_restart
        solver.p[:, :] = p_restart
        solver.t = float(t_restart)
        if solver.ibm is not None:
            solver.ibm.restore_first_free_y_circle_state(
                resume_metadata,
                time=solver.t,
            )
            if args.cylinder_downstream and args.cylinder_free_y_dof:
                rear_metadata = {
                    target: resume_metadata[source]
                    for source, target in (
                        ("cylinder_downstream_center_x", "cylinder_center_x"),
                        ("cylinder_downstream_center_y", "cylinder_center_y"),
                        ("cylinder_downstream_velocity_y", "cylinder_free_y_velocity"),
                        ("cylinder_downstream_last_force_x", "cylinder_free_force_x"),
                        ("cylinder_downstream_last_force_y", "cylinder_free_force_y"),
                    ) if source in resume_metadata
                }
                solver.ibm.restore_free_y_circle_state(1, rear_metadata, time=solver.t)
        if solver.t >= args.t_end - 1e-12:
            raise ValueError(
                f"Resume snapshot t={solver.t:.4f} is already at/after "
                f"t_end={args.t_end:.4f}"
            )
        if is_root and args.verbose:
            print(
                f"  Resuming from : {resume_snapshot} "
                f"(t={solver.t:.4f})"
            )

    # ------------------------------------------------------------------
    # Output directory
    # ------------------------------------------------------------------
    if is_root:
        os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # Time loop
    # ------------------------------------------------------------------
    t_save_next = 0.0
    if resume_snapshot is not None:
        t_save_next = (np.floor(solver.t / args.save_dt) + 1.0) * args.save_dt
    step_count = 0

    if is_root and args.verbose:
        print(f"\n  Starting time loop …")

    resuming = resume_snapshot is not None
    with (_monitor_y_velocity_squared(args, solver, is_root, resume=resuming) as monitor_y,
          _monitor_y_velocity_squared(args, solver, is_root, tandem=True,
                                      resume=resuming) as monitor_tandem):
        monitor_y()
        monitor_tandem()
        while solver.t < args.t_end - 1e-12:
            dt = solver.suggest_dt(cfl_target=args.cfl)
            if getattr(args, "airfoil_max_dt", 0.):
                dt = min(dt, args.airfoil_max_dt)
            dt = min(dt, args.t_end - solver.t)

            solver.step(dt)
            step_count += 1
            velocity_y_squared = monitor_y()
            tandem_velocity_squared = monitor_tandem()

            # ---- diagnostics ----
            if is_root and args.verbose and step_count % 50 == 0:
                div_max = np.max(np.abs(solver.divergence()))
                cfl_val = solver.cfl(dt)
                power_proxy = ("" if velocity_y_squared is None else
                               f"  y_dot^2={velocity_y_squared:.6e}")
                if tandem_velocity_squared is not None:
                    power_proxy += f"  tandem_sum_y_dot^2={tandem_velocity_squared:.2g}"
                print(f"  t={solver.t:8.4f}  dt={dt:.2e}  "
                      f"|div u|_max={div_max:.2e}  CFL={cfl_val:.3f}{power_proxy}")

            # ---- save snapshot ----
            if solver.t >= t_save_next - 1e-12 or solver.t >= args.t_end - 1e-12:
                if is_root:
                    snap_path = os.path.join(
                        args.outdir, f"snap_{solver.t:08.4f}.npz")
                    save_snapshot(snap_path, solver.u, solver.v, solver.p,
                                  solver.t,
                                  meta=_snapshot_metadata(args, solver),
                                  extra=_snapshot_extra_fields(solver),
                                  fmt="numpy")
                t_save_next += args.save_dt

    if is_root and args.verbose:
        print(f"\n  Done.  t_final={solver.t:.4f},  steps={step_count}")

    if is_root and on_complete is not None:
        on_complete(solver, grid, args)
    return solver
