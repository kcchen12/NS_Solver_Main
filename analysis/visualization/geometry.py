"""Geometry outlines and runtime grid and field plots."""

import os
from pathlib import Path

import numpy as np

from src.geometry.setup import (
    _resolve_indent_geometry, _expected_nonuniform_band, _resolve_experiment_overrides,
    _resolve_polygon_geometry, _cylinder_center_at_time, _resolve_downstream_cylinder_geometry,
    _resolve_airfoil_geometry,
)

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"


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
