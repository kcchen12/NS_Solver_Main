"""Generate requested reports and visualizations after a simulation."""

import os
from pathlib import Path

from src.geometry.setup import _resolve_cylinder_geometry
from analysis.visualization.geometry import _ensure_results_dir, _plot_grid
from analysis.single.aerodynamics import (
    run_analysis as run_aero_analysis,
    plot_drag_decomposition,
    plot_y_oscillation_strouhal,
    plot_shedding_spectrum,
    save_pressure_coefficient_report,
)
from analysis.single.time_average import plot_time_averaged_fields, save_time_averaged_fields
from analysis.visualization.viewer import find_latest_snapshot
from analysis.visualization.viewer import plot_ibm_forcing, plot_vorticity_video
from tools.interpolate_restart import build_uniform_target_grid, interpolate_restart_file


SCRIPT_DIR = str(Path(__file__).resolve().parents[2])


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


def generate_outputs(grid, args, plot_history):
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
                plot_history(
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
