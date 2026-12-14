"""
main.py — 2-D incompressible Navier-Stokes solver driver.

Simulates **uniform flow in a 2-D box** using:
    - MAC staggered Cartesian grid
    - Finite-volume spatial discretisation
    - SSP-RK3 time integration
    - Fractional-step (projection) pressure-velocity coupling
    - Convective outflow at the right boundary
    - No-slip walls on top and bottom
    - Inflow at the left boundary
    - (Optional) Immersed-boundary cylinder demo

Usage
-----
Serial run (reads configs/reference.toml by default)::

    python main.py

OpenMP run::

    python build_openmp.py
    python main.py --backend openmp --threads 4

Command-line arguments override config file values::

    --config    Path to TOML or legacy TXT        [default: configs/reference.toml]
    --nx        Number of cells in x             [default: from config]
    --ny        Number of cells in y             [default: from config]
    --lx        Domain length in x               [default: from config]
    --ly        Domain length in y               [default: from config]
    --re        Reynolds number                  [default: from config]
    --t_end     End time                         [default: from config]
    --cfl       Target CFL number                [default: from config]
    --save_dt   Interval between snapshots       [default: from config]
    --outdir    Output directory                 [default: from config]
    --cylinder  Add an immersed-boundary cylinder [flag]
    --experiment-config  Path to experimental cylinder config [default: experimental_config.txt]
    --plot      Save matplotlib plots at the end  [default: from post config]
"""

import argparse
import os
from pathlib import Path

from src.configuration import read_inputs, save_resolved
from src.backends.threading_config import configure_thread_environment

if __name__ == "__main__":
    _backend_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    try:
        _inputs = read_inputs(None, Path(__file__).resolve().parent)
    except ValueError as exc:
        _backend_parser.error(str(exc))
    _flow_config = _inputs[1]
    _backend_parser.add_argument("--backend", choices=("numpy", "openmp"),
                                 default=_flow_config.get("backend", "numpy"))
    _backend_parser.add_argument("--pressure-backend", choices=("scipy", "pardiso"),
                                 default=_flow_config.get("pressure_backend", "scipy"))
    _backend_args = _backend_parser.parse_known_args()[0]
    if _backend_args.backend == "openmp" or _backend_args.pressure_backend == "pardiso":
        configure_thread_environment(pardiso=_backend_args.pressure_backend == "pardiso")

import numpy as np

from src.solver import FractionalStepSolver
from src.solver.simulation import simulate
from src.io_utils import split_run_results_dir
from src.geometry.setup import (
    _normalize_cylinder_rotation_mode,
    _normalize_cylinder_translation_mode,
    _normalize_ibm_shape,
    _normalize_cylinder_geometry_mode,
    _normalize_cylinder_experiment_mode,
    _format_free_displacement_percent,
    _format_free_positive_or_off,
    _expected_nonuniform_band,
    _resolve_cylinder_geometry,
    _resolve_downstream_cylinder_geometry,
    _resolve_cylinder_translation,
    _cylinder_center_at_time,
    _resolve_indent_geometry,
    _resolve_experiment_overrides,
    _resolve_airfoil_geometry,
    _parse_polygon_points,
    _resolve_polygon_geometry,
    _cylinder_angular_velocity,
    _kinematic_viscosity,
    configure_bodies,
)
from src.configuration.cli import (
    _normalize_bc_type,
    _normalize_farfield_mode,
    _experimental_default,
    _parse_free_displacement_percent,
    _parse_free_positive_or_off,
    _experimental_displacement_percent,
    _experimental_positive_or_off,
    _truncate_grid_metadata_y,
    _apply_y_truncation_to_args,
    parse_args,
)
from src.solver.runtime_grid import (
    _grid_metadata_path,
    _grid_matches_args,
    _nonuniform_metadata_matches_args,
    prepare_uniform_grid,
    prepare_nonuniform_grid,
    get_runtime_grid,
)
from src.solver.checkpoints import (
    _latest_snapshot_path,
    _resolve_resume_snapshot,
    _snapshot_metadata,
    _snapshot_extra_fields,
    _trim_velocity_history,
    _monitor_y_velocity_squared,
)
from analyze_aerodynamics import (
    run_analysis as run_aero_analysis,
    plot_drag_decomposition,
    plot_y_oscillation_strouhal,
    plot_shedding_spectrum,
    save_pressure_coefficient_report,
)
from time_average_snapshots import plot_time_averaged_fields, save_time_averaged_fields
from view_snapshot_viewer import find_latest_snapshot, plot_coeff_history
from view_snapshot_viewer import plot_ibm_forcing, plot_vorticity_video
from interpolate_restart import build_uniform_target_grid, interpolate_restart_file


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")


def _ensure_results_dir(args) -> str:
    results_dir = os.path.abspath(getattr(args, "results_dir", None) or RESULTS_DIR)
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


def _airfoil_outline_points(
    cx: float,
    cy: float,
    chord: float,
    thickness_ratio: float,
    angle_deg: float,
    n_points: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    s = np.linspace(0.0, 1.0, int(n_points))
    yt = 5.0 * thickness_ratio * chord * (
        0.2969 * np.sqrt(s)
        - 0.1260 * s
        - 0.3516 * s ** 2
        + 0.2843 * s ** 3
        - 0.1015 * s ** 4
    )
    x_upper = s * chord - 0.5 * chord
    x_lower = x_upper[::-1]
    y_upper = yt
    y_lower = -yt[::-1]
    x_local = np.concatenate([x_upper, x_lower])
    y_local = np.concatenate([y_upper, y_lower])
    angle = np.deg2rad(float(angle_deg))
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    x = float(cx) + cos_a * x_local - sin_a * y_local
    y = float(cy) + sin_a * x_local + cos_a * y_local
    return x, y


def _plot_ibm_outline(
    ax,
    args,
    color: str = "white",
    linewidth: float = 1.6,
    time: float = 0.0,
    center_override: tuple[float, float] | None = None,
    downstream_center_override: tuple[float, float] | None = None,
) -> None:
    cx, cy, radius = _cylinder_center_at_time(args, time)
    if center_override is not None:
        cx, cy = center_override
    shape = _resolve_experiment_overrides(args)
    theta = np.linspace(0.0, 2.0 * np.pi, 361)
    downstream = _resolve_downstream_cylinder_geometry(args)
    if downstream is not None:
        rear_x, rear_y, rear_radius = downstream
        if downstream_center_override is not None:
            rear_x, rear_y = downstream_center_override
        ax.plot(rear_x + rear_radius * np.cos(theta),
                rear_y + rear_radius * np.sin(theta),
                color=color, linewidth=linewidth, zorder=6)
    x = cx + radius * np.cos(theta)
    y = cy + radius * np.sin(theta)
    if shape == "circle":
        ax.plot(x, y, color=color, linewidth=linewidth, zorder=6)
        return
    if shape == "square":
        half_side = radius
        left = cx - half_side
        right = cx + half_side
        bottom = cy - half_side
        top = cy + half_side
        ax.plot(
            [left, right, right, left, left],
            [bottom, bottom, top, top, bottom],
            color=color,
            linewidth=linewidth,
            zorder=6,
        )
        return
    if shape == "airfoil":
        chord, thickness_ratio, angle_deg = _resolve_airfoil_geometry(args, radius)
        x_airfoil, y_airfoil = _airfoil_outline_points(
            cx,
            cy,
            chord,
            thickness_ratio,
            angle_deg,
        )
        ax.plot(x_airfoil, y_airfoil, color=color, linewidth=linewidth, zorder=6)
        return
    if shape == "polygon":
        points, angle_deg = _resolve_polygon_geometry(args)
        angle = np.deg2rad(angle_deg)
        cos_a = np.cos(angle)
        sin_a = np.sin(angle)
        x_poly = cx + cos_a * points[:, 0] - sin_a * points[:, 1]
        y_poly = cy + sin_a * points[:, 0] + cos_a * points[:, 1]
        ax.plot(
            np.r_[x_poly, x_poly[0]],
            np.r_[y_poly, y_poly[0]],
            color=color,
            linewidth=linewidth,
            zorder=6,
        )
        return

    indent_width, indent_depth = _resolve_indent_geometry(args, radius)
    notch_left = cx - 0.5 * indent_width
    notch_right = cx + 0.5 * indent_width
    notch_bottom = cy + radius - indent_depth
    wall_top = cy + np.sqrt(max(radius ** 2 - (0.5 * indent_width) ** 2, 0.0))
    notch_mask = (
        (x >= notch_left)
        & (x <= notch_right)
        & (y >= notch_bottom)
    )
    if np.all(notch_mask):
        ax.plot(x, y, color=color, linewidth=linewidth, zorder=6)
        return

    x_visible = x.copy()
    y_visible = y.copy()
    x_visible[notch_mask] = np.nan
    y_visible[notch_mask] = np.nan
    ax.plot(x_visible, y_visible, color=color, linewidth=linewidth, zorder=6)

    ax.plot(
        [notch_left, notch_left, notch_right, notch_right],
        [wall_top, notch_bottom, notch_bottom, wall_top],
        color=color,
        linewidth=linewidth,
        zorder=6,
    )


def run(args, grid=None, grid_loaded_from_file=False):
    def finish(solver, runtime_grid, options):
        _run_auto_outputs(runtime_grid, options)
        if options.plot:
            _plot_results(solver, runtime_grid, options)

    return simulate(args, grid, grid_loaded_from_file, on_complete=finish)


def _plot_results(solver, grid, args):
    try:
        import matplotlib
        matplotlib.use("Agg")          # non-interactive backend for CI
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available – skipping plots.")
        return

    nx, ny = grid.nx, grid.ny

    # Interpolate to cell centres
    u_c = 0.5 * (solver.u[:-1, :] + solver.u[1:, :])
    v_c = 0.5 * (solver.v[:, :-1] + solver.v[:, 1:])
    # 2-D scalar vorticity: omega_z = dv/dx - du/dy
    edge_x = 2 if grid.nx >= 3 else 1
    edge_y = 2 if grid.ny >= 3 else 1
    dv_dx = np.gradient(v_c, grid.xc, axis=0, edge_order=edge_x)
    du_dy = np.gradient(u_c, grid.yc, axis=1, edge_order=edge_y)
    omega = dv_dx - du_dy

    X, Y = np.meshgrid(grid.xc, grid.yc, indexing="ij")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    if args.cylinder and args.draw_cylinder_overlay:
        # Draw the immersed cylinder on every panel so geometry alignment
        # is visible in vorticity, pressure, and velocity plots.
        center_override = None
        downstream_center_override = None
        if (
            args.cylinder_free_x_dof
            or args.cylinder_free_y_dof
            or args.cylinder_free_theta_dof
        ) and solver.ibm is not None:
            free_state = solver.ibm.first_free_y_circle_state(time=solver.t)
            if free_state is not None:
                center_override = (
                    free_state["center_x"],
                    free_state["center_y"],
                )
            if args.cylinder_downstream and args.cylinder_free_y_dof:
                rear_state = solver.ibm.free_y_circle_state(1, time=solver.t)
                downstream_center_override = (rear_state["center_x"], rear_state["center_y"])
        for ax in axes:
            _plot_ibm_outline(
                ax,
                args,
                color="black",
                linewidth=1.6,
                time=solver.t,
                center_override=center_override,
                downstream_center_override=downstream_center_override,
            )

    # Vorticity: use robust clipping + high-contrast diverging map
    # so coherent structures are easier to read.
    wmax = float(np.percentile(np.abs(omega), 99.0))
    wmax = max(wmax, 1e-8)
    levels = np.linspace(-wmax, wmax, 81)
    im0 = axes[0].contourf(X, Y, omega, levels=levels,
                           cmap="seismic", extend="both")
    fig.colorbar(im0, ax=axes[0])
    axes[0].set_title(r"Vorticity $\omega_z$")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_aspect("equal")

    # Pressure
    im1 = axes[1].contourf(X, Y, solver.p, 50, cmap="RdBu_r")
    fig.colorbar(im1, ax=axes[1])
    axes[1].set_title("Pressure p")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")
    axes[1].set_aspect("equal")

    fig.suptitle(f"Re={args.re:.0f},  t={solver.t:.3f}")
    fig.tight_layout()

    plot_path = os.path.join(_ensure_results_dir(args), "result.png")
    fig.savefig(plot_path, dpi=150)
    print(f"  Plot saved to {plot_path}")
    plt.close(fig)


def _plot_grid(grid, args):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.collections import LineCollection
    except ImportError:
        print("matplotlib not available - skipping grid plot.")
        return

    x_edges = np.asarray(grid.xf, dtype=float)
    y_edges = np.asarray(grid.yf, dtype=float)
    Xf, Yf = np.meshgrid(x_edges, y_edges, indexing="ij")

    dx = np.asarray(grid.dx_cells, dtype=float)
    dy = np.asarray(grid.dy_cells, dtype=float)
    cell_area = dx[:, np.newaxis] * dy[np.newaxis, :]
    density = 1.0 / np.maximum(cell_area, 1e-30)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    mesh_ax = axes[0]
    vertical_segments = [
        [(float(x), float(grid.y_min)), (float(x), float(grid.y_max))]
        for x in x_edges
    ]
    horizontal_segments = [
        [(float(grid.x_min), float(y)), (float(grid.x_max), float(y))]
        for y in y_edges
    ]
    mesh_ax.add_collection(LineCollection(
        vertical_segments, colors="0.15", linewidths=0.6))
    mesh_ax.add_collection(LineCollection(
        horizontal_segments, colors="0.15", linewidths=0.6))
    mesh_ax.set_xlim(grid.x_min, grid.x_max)
    mesh_ax.set_ylim(grid.y_min, grid.y_max)
    mesh_ax.set_aspect("equal")
    mesh_ax.set_title("Physical Grid")
    mesh_ax.set_xlabel("x")
    mesh_ax.set_ylabel("y")

    density_ax = axes[1]
    density_im = density_ax.pcolormesh(
        Xf, Yf, density, shading="flat", cmap="viridis")
    fig.colorbar(density_im, ax=density_ax,
                 label=r"Cell density $1/(\Delta x \Delta y)$")
    density_ax.set_xlim(grid.x_min, grid.x_max)
    density_ax.set_ylim(grid.y_min, grid.y_max)
    density_ax.set_aspect("equal")
    density_ax.set_title("Point Concentration")
    density_ax.set_xlabel("x")
    density_ax.set_ylabel("y")

    spacing_ax = axes[2]
    spacing_ax.plot(grid.xc, grid.dx_cells,
                    label=r"$\Delta x$ at $x_c$", color="#d95f02", lw=2.0)
    spacing_ax.plot(grid.yc, grid.dy_cells,
                    label=r"$\Delta y$ at $y_c$", color="#1b9e77", lw=2.0)
    spacing_ax.set_title("Cell Spacing")
    spacing_ax.set_xlabel("Physical coordinate")
    spacing_ax.set_ylabel("Cell width")
    spacing_ax.grid(True, alpha=0.25)
    spacing_ax.legend()

    if args.grid_type == "nonuniform":
        from matplotlib.patches import Rectangle
        band_start_x, band_end_x, band_start_y, band_end_y = _expected_nonuniform_band(
            args)
        rect_width = band_end_x - band_start_x
        rect_height = band_end_y - band_start_y
        mesh_ax.add_patch(
            Rectangle(
                (band_start_x, band_start_y),
                rect_width,
                rect_height,
                fill=False,
                ec="#c1121f",
                ls="--",
                lw=1.4,
                alpha=0.9,
            )
        )
        density_ax.add_patch(
            Rectangle(
                (band_start_x, band_start_y),
                rect_width,
                rect_height,
                fill=False,
                ec="white",
                ls="--",
                lw=1.2,
                alpha=0.9,
            )
        )

    if args.cylinder and args.draw_cylinder_overlay:
        _plot_ibm_outline(mesh_ax, args, color="#001219", linewidth=1.8)
        _plot_ibm_outline(density_ax, args, color="white", linewidth=1.6)

    fig.suptitle(
        f"Grid type={args.grid_type}"
        f"{', mode=center-uniform' if args.grid_type == 'nonuniform' else ''}, "
        f"nx={grid.nx}, ny={grid.ny}, "
        f"dx_min={grid.dx_min:.4g}, dy_min={grid.dy_min:.4g}"
    )
    fig.tight_layout()

    plot_path = os.path.join(_ensure_results_dir(args), "grid.png")
    fig.savefig(plot_path, dpi=180)
    print(f"  Grid plot saved to {plot_path}")
    plt.close(fig)


def _plot_auto_coeff_history(aero_series_path, settled_t_min, save_name="coeff_history.png"):
    plot_coeff_history(
        aero_series_path,
        save_name=save_name,
        coeff_t_min=0.0,
        settled_coeff_t_min=settled_t_min,
        results_dir=os.path.dirname(aero_series_path) or ".",
    )


def _resolve_restart_interpolation_output_path(args) -> str:
    outdir = str(args.restart_interpolation_outdir).strip()
    if not outdir:
        outdir = "restart_output"
    if not os.path.isabs(outdir):
        outdir = os.path.join(SCRIPT_DIR, outdir)
    filename = os.path.basename(str(args.restart_interpolation_filename).strip())
    return os.path.join(outdir, filename)


def _auto_generate_restart_interpolation(latest_snapshot: str, grid, args) -> str:
    target_nx = int(args.restart_interpolation_nx)
    target_ny = int(args.restart_interpolation_ny)
    if target_nx <= 0:
        target_nx = 2 * int(grid.nx)
    if target_ny <= 0:
        target_ny = 2 * int(grid.ny)

    target_grid = build_uniform_target_grid(
        nx=target_nx,
        ny=target_ny,
        source_grid=grid,
    )
    restart_path = _resolve_restart_interpolation_output_path(args)
    interpolate_restart_file(
        latest_snapshot,
        restart_path,
        target_grid=target_grid,
        source_grid=grid,
        method=args.restart_interpolation_method,
        write_grid=bool(args.restart_interpolation_write_grid),
    )
    return restart_path


def _run_auto_outputs(grid, args):
    results_dir = _ensure_results_dir(args)
    explicit_results_dir = getattr(args, "results_dir", None)

    def plot_file(name):
        return os.path.join(results_dir, name) if explicit_results_dir else name

    if args.auto_generate_grid_spacing:
        _plot_grid(grid, args)

    need_aero_series = (
        args.auto_generate_coeff_history
        or args.auto_generate_aero_report
        or args.auto_generate_shedding_spectrum
        or args.auto_generate_y_oscillation_strouhal
        or args.auto_generate_drag_decomposition
        or args.auto_generate_drag_decomposition_plot
    )
    aero_series_path = os.path.join(results_dir, "aero.csv")
    aero_report_path = os.path.join(results_dir, "aero_report.txt")
    drag_decomposition_path = os.path.join(results_dir, "drag_decomposition.csv")
    aero_ready = False

    if need_aero_series:
        try:
            status = run_aero_analysis(
                indir=args.outdir,
                pattern="snap_*.npz",
                config=args.config,
                u_ref=args.inflow_u,
                use_cylinder_diameter=bool(
                    args.re_is_cylinder_based and args.cylinder),
                t_min=args.auto_aero_t_min,
                save_series=aero_series_path,
                save_drag_decomposition=(
                    drag_decomposition_path
                    if (
                        args.auto_generate_drag_decomposition
                        or args.auto_generate_drag_decomposition_plot
                    )
                    else None
                ),
                save_report=aero_report_path if args.auto_generate_aero_report else None,
                force_source="surface-full",
                surface_sample_offset_factor=args.surface_sample_offset_factor,
                stats_t_min=args.auto_aero_stats_t_min,
                include_harvested_power=getattr(args, "auto_include_harvested_power", False),
                harvested_power_t_min=getattr(args, "auto_harvested_power_t_min", None),
            )
            aero_ready = status == 0 and os.path.exists(aero_series_path)
            if status != 0:
                print("  Warning: automatic aerodynamic post-processing failed.")
        except Exception as exc:
            print(
                f"  Warning: automatic aerodynamic post-processing failed: {exc}"
            )

    if args.auto_generate_drag_decomposition_plot:
        if aero_ready and os.path.exists(drag_decomposition_path):
            try:
                plot_drag_decomposition(
                    drag_decomposition_path,
                    save_name="drag_decomposition.png",
                    t_min=args.auto_coeff_t_min,
                    results_dir=results_dir,
                )
            except Exception as exc:
                print(
                    "  Warning: automatic drag-decomposition plot failed: "
                    f"{exc}"
                )
        else:
            print(
                "  Warning: automatic drag-decomposition plot skipped because "
                "the decomposition series was not generated."
            )

    if args.auto_generate_coeff_history:
        if aero_ready:
            try:
                _plot_auto_coeff_history(
                    aero_series_path,
                    args.auto_aero_stats_t_min,
                    save_name=plot_file("coeff_history.png"),
                )
            except Exception as exc:
                print(
                    f"  Warning: automatic coefficient-history plot failed: {exc}")
        else:
            print(
                "  Warning: automatic coefficient-history plot skipped because "
                "the aerodynamic series was not generated."
            )

    if args.auto_generate_shedding_spectrum:
        if aero_ready:
            try:
                _, _, r = _resolve_cylinder_geometry(args)
                char_length = 2.0 * r if args.cylinder else 1.0
                plot_shedding_spectrum(
                    aero_series_path,
                    save_name="shedding_spectrum.png",
                    t_min=args.auto_shedding_spectrum_t_min,
                    window=args.auto_shedding_spectrum_window,
                    num_windows=args.auto_shedding_spectrum_num_windows,
                    f_min=0.05,
                    f_max=2.0,
                    char_length=char_length,
                    u_ref=args.inflow_u,
                    results_dir=results_dir,
                )
            except Exception as exc:
                print(
                    f"  Warning: automatic shedding-spectrum plot failed: {exc}"
                )
        else:
            print(
                "  Warning: automatic shedding-spectrum plot skipped because "
                "the aerodynamic series was not generated."
            )

    if args.auto_generate_y_oscillation_strouhal:
        if aero_ready:
            try:
                _, _, r = _resolve_cylinder_geometry(args)
                char_length = 2.0 * r if args.cylinder else 1.0
                plot_y_oscillation_strouhal(
                    aero_series_path,
                    indir=args.outdir,
                    pattern="snap_*.npz",
                    save_name="y_oscillation_strouhal.png",
                    t_min=args.auto_aero_t_min,
                    f_min=0.05,
                    f_max=2.0,
                    char_length=char_length,
                    u_ref=args.inflow_u,
                    results_dir=results_dir,
                )
            except Exception as exc:
                print(
                    "  Warning: automatic y-oscillation/Strouhal plot failed: "
                    f"{exc}"
                )
        else:
            print(
                "  Warning: automatic y-oscillation/Strouhal plot skipped "
                "because the aerodynamic series was not generated."
            )

    latest_snapshot = None
    if (
        args.auto_generate_ibm_forcing
        or args.auto_generate_vorticity_video
        or args.auto_generate_pressure_coefficient_theta
        or args.auto_generate_restart_interpolation
    ):
        latest_snapshot = find_latest_snapshot(dirpath=args.outdir)
        if latest_snapshot is None:
            print(
                "  Warning: automatic snapshot post-processing skipped because no snapshots were found.")
            return

    if args.auto_generate_ibm_forcing:
        try:
            plot_ibm_forcing(latest_snapshot, save_name=plot_file("ibm_forcing.png"),
                             results_dir=results_dir)
        except Exception as exc:
            print(f"  Warning: automatic IBM-forcing plot failed: {exc}")

    if args.auto_generate_pressure_coefficient_theta:
        try:
            cx, cy, r = _resolve_cylinder_geometry(args)
            save_pressure_coefficient_report(
                latest_snapshot,
                u_ref=args.inflow_u,
                save_csv=plot_file("pressure_coefficient_theta.csv"),
                save_plot=plot_file("pressure_coefficient_theta.png"),
                config_path=args.config,
                cylinder_center=(cx, cy),
                cylinder_radius=r,
                results_dir=results_dir,
            )
        except Exception as exc:
            print(
                f"  Warning: automatic pressure-coefficient report failed: {exc}"
            )

    if args.auto_generate_vorticity_video:
        try:
            plot_vorticity_video(
                snapshot_dir=args.outdir,
                save_name=plot_file("vorticity.gif"),
                frame_stride=max(int(args.auto_vorticity_video_frame_stride), 1),
                verbose=bool(args.verbose),
                config_path=args.config,
                draw_cylinder_overlay=bool(args.draw_cylinder_overlay),
                results_dir=results_dir,
            )
        except Exception as exc:
            print(f"  Warning: automatic vorticity video failed: {exc}")

    if args.auto_generate_restart_interpolation:
        try:
            restart_path = _auto_generate_restart_interpolation(
                latest_snapshot,
                grid,
                args,
            )
            print(f"Saved interpolated restart snapshot: {restart_path}")
        except Exception as exc:
            print(f"  Warning: automatic restart interpolation failed: {exc}")

    if args.auto_generate_time_averaged_fields or args.auto_generate_time_averaged_plots:
        try:
            averaged_path = save_time_averaged_fields(
                indir=args.outdir,
                t_min=args.auto_aero_t_min,
                results_dir=results_dir,
                save_name="time_averaged_fields.npz",
            )
            print(
                f"Saved time-averaged fields: "
                f"{os.path.join(results_dir, 'time_averaged_fields.npz')}"
            )
            if args.auto_generate_time_averaged_plots:
                plot_path = plot_time_averaged_fields(
                    averaged_path,
                    save_name="time_averaged_fields.png",
                    results_dir=results_dir,
                )
                print(f"Saved time-averaged field plot: {plot_path}")
        except Exception as exc:
            print(f"  Warning: automatic time-averaged fields failed: {exc}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    args = parse_args(_inputs)
    results_dir = split_run_results_dir(args.outdir)
    if results_dir is not None:
        RESULTS_DIR = str(results_dir)
    runtime_grid, loaded_from_file = get_runtime_grid(args)
    save_resolved(args)
    run(args, grid=runtime_grid, grid_loaded_from_file=loaded_from_file)
