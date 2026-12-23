"""Snapshot metadata, restart selection and motion histories."""

import csv
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from src.geometry.setup import (
    _cylinder_angular_velocity,
    _cylinder_center_at_time,
    _resolve_downstream_cylinder_geometry,
)
from src.io_utils import split_run_results_dir


SCRIPT_DIR = str(Path(__file__).resolve().parents[2])


def _latest_snapshot_path(outdir: str) -> str | None:
    if not os.path.isdir(outdir):
        return None
    snapshots = [
        os.path.join(outdir, name)
        for name in os.listdir(outdir)
        if (
            name.startswith("snap_")
            and name.endswith(".npz")
            and os.path.getsize(os.path.join(outdir, name)) > 0
        )
    ]
    best_path = None
    best_time = -np.inf
    for path in snapshots:
        try:
            with np.load(path, allow_pickle=False) as data:
                for key in ("u", "v", "p", "t"):
                    if key not in data:
                        raise KeyError(key)
                snapshot_time = float(data["t"])
            if snapshot_time > best_time:
                best_time = snapshot_time
                best_path = path
        except (OSError, ValueError, KeyError):
            continue
    return best_path


def _resolve_resume_snapshot(args) -> str | None:
    resume_from = str(args.resume_from).strip()
    if resume_from:
        path = resume_from
        if not os.path.isabs(path):
            path = os.path.join(SCRIPT_DIR, path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Resume snapshot not found: {path}")
        return path
    if args.resume_latest:
        path = _latest_snapshot_path(args.outdir)
        if path is None:
            raise FileNotFoundError(
                f"No snap_*.npz files found in resume outdir: {args.outdir}"
            )
        return path
    return None


def _snapshot_metadata(args, solver) -> dict:
    metadata = {
        "t": solver.t,
        "nx": args.nx,
        "ny": args.ny,
        "lx": args.lx,
        "ly": args.ly,
        "x_min": args.x_min,
        "x_max": args.x_max,
        "y_min": args.y_min,
        "y_max": args.y_max,
        "re": args.re,
        "re_is_cylinder_based": bool(args.re_is_cylinder_based),
        "experimental_config_enabled": bool(args.experimental_config_enabled),
        "cylinder_free_x_dof": bool(args.cylinder_free_x_dof),
        "cylinder_free_x_mass": float(args.cylinder_free_x_mass),
        "cylinder_free_x_damping": float(args.cylinder_free_x_damping),
        "cylinder_free_x_stiffness": float(args.cylinder_free_x_stiffness),
        "cylinder_free_x_force_relaxation": float(args.cylinder_free_x_force_relaxation),
        "cylinder_free_x_max_displacement_percent": float(args.cylinder_free_x_max_displacement_percent),
        "cylinder_free_x_max_speed": float(args.cylinder_free_x_max_speed),
        "cylinder_free_x_release_time": float(args.cylinder_free_x_release_time),
        "cylinder_free_y_dof": bool(args.cylinder_free_y_dof),
        "cylinder_free_y_mass": float(args.cylinder_free_y_mass),
        "cylinder_free_y_damping": float(args.cylinder_free_y_damping),
        "cylinder_free_y_stiffness": float(args.cylinder_free_y_stiffness),
        "cylinder_free_y_force_relaxation": float(args.cylinder_free_y_force_relaxation),
        "cylinder_free_y_max_displacement_percent": float(args.cylinder_free_y_max_displacement_percent),
        "cylinder_free_y_max_speed": float(args.cylinder_free_y_max_speed),
        "cylinder_free_y_release_time": float(args.cylinder_free_y_release_time),
        "cylinder_free_theta_dof": bool(args.cylinder_free_theta_dof),
        "cylinder_free_theta_inertia": float(args.cylinder_free_theta_inertia),
        "cylinder_free_theta_damping": float(args.cylinder_free_theta_damping),
        "cylinder_free_theta_stiffness": float(args.cylinder_free_theta_stiffness),
        "cylinder_free_theta_moment_relaxation": float(args.cylinder_free_theta_moment_relaxation),
        "cylinder_free_theta_max_angle_deg": float(args.cylinder_free_theta_max_angle_deg),
        "cylinder_free_theta_max_angular_speed": float(args.cylinder_free_theta_max_angular_speed),
        "ibm_force_x": solver.last_ibm_force_x,
        "ibm_force_y": solver.last_ibm_force_y,
        "y_truncation_enabled": bool(args.y_truncation_enabled),
        "y_truncation_cells_each_end": int(args.y_truncation_cells_each_end),
        "source_ny_before_y_truncation": int(args.source_ny_before_y_truncation),
        "source_y_min_before_y_truncation": float(args.source_y_min_before_y_truncation),
        "source_y_max_before_y_truncation": float(args.source_y_max_before_y_truncation),
        "cylinder_enabled": bool(args.cylinder),
        "cylinder_omega": _cylinder_angular_velocity(args, solver.t),
    }
    if args.cylinder:
        cx, cy, radius = _cylinder_center_at_time(args, solver.t)
        if (
            args.cylinder_free_x_dof
            or args.cylinder_free_y_dof
            or args.cylinder_free_theta_dof
        ) and solver.ibm is not None:
            free_state = solver.ibm.first_free_y_circle_state(time=solver.t)
            if free_state is not None:
                cx = free_state["center_x"]
                cy = free_state["center_y"]
                metadata["cylinder_free_x_velocity"] = free_state["velocity_x"]
                metadata["cylinder_free_x_displacement"] = free_state["displacement_x"]
                metadata["cylinder_free_x_active"] = free_state["active_x"]
                metadata["cylinder_free_x_release_time"] = free_state["release_time_x"]
                metadata["cylinder_free_y_velocity"] = free_state["velocity_y"]
                metadata["cylinder_free_y_displacement"] = free_state["displacement_y"]
                metadata["cylinder_free_y_active"] = free_state["active_y"]
                metadata["cylinder_free_y_release_time"] = free_state["release_time_y"]
                metadata["cylinder_free_theta_angle"] = free_state["angle"]
                metadata["cylinder_free_theta_angle_deg"] = np.rad2deg(free_state["angle"])
                metadata["cylinder_free_theta_angular_velocity"] = free_state["angular_velocity"]
                metadata["ibm_moment_z"] = free_state["last_moment_z"]
                metadata["cylinder_free_force_x"] = free_state["last_force_x"]
                metadata["cylinder_free_force_y"] = free_state["last_force_y"]
        foil = getattr(solver.ibm, "airfoil", None)
        if foil is not None:
            cy, angle, speed, omega = foil.state(solver.t)
            metadata.update(airfoil_angle_rad=angle, airfoil_speed=speed,
                            cylinder_omega=omega, airfoil_chord=foil.chord,
                            airfoil_pivot=foil.pivot, ibm_moment_z=solver.ibm.airfoil_moment)
        metadata["cylinder_center_x"] = cx
        metadata["cylinder_center_y"] = cy
        metadata["cylinder_radius"] = radius
    downstream = _resolve_downstream_cylinder_geometry(args)
    metadata["cylinder_downstream_enabled"] = downstream is not None
    if downstream is not None:
        rear_x, rear_y, rear_radius = downstream
        rear_state = solver.ibm.free_y_circle_state(1, time=solver.t) if args.cylinder_free_y_dof else None
        if rear_state is not None:
            rear_x, rear_y = rear_state["center_x"], rear_state["center_y"]
            for key in ("velocity_y", "last_force_x", "last_force_y"):
                metadata[f"cylinder_downstream_{key}"] = rear_state[key]
        metadata.update({
            "cylinder_downstream_center_x": rear_x,
            "cylinder_downstream_center_y": rear_y,
            "cylinder_downstream_radius": rear_radius,
            "cylinder_downstream_spacing_ratio": float(args.cylinder_downstream_spacing_ratio),
        })
    return metadata


def _snapshot_extra_fields(solver) -> dict:
    return {
        "ibm_forcing_u_face": solver.last_ibm_forcing_u,
        "ibm_forcing_v_face": solver.last_ibm_forcing_v,
        "ibm_forcing_x_cell": solver.last_ibm_forcing_xc,
        "ibm_forcing_y_cell": solver.last_ibm_forcing_yc,
    }


def _trim_velocity_history(path, header, restart_time):
    """Keep the samples before the checkpoint and discard the old continuation."""
    output = tempfile.NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=os.path.dirname(path), delete=False
    )
    try:
        with output, open(path, newline="", encoding="utf-8") as source:
            rows = csv.reader(source)
            if next(rows, None) != header:
                raise ValueError(f"Unexpected velocity history columns in {path}")
            writer = csv.writer(output)
            writer.writerow(header)
            for row in rows:
                if row and float(row[0]) >= restart_time:
                    break
                if row:
                    writer.writerow(row)
        os.replace(output.name, path)
    finally:
        if os.path.exists(output.name):
            os.unlink(output.name)


@contextmanager
def _monitor_y_velocity_squared(args, solver, is_root, tandem=False, *, resume=False):
    """Stream individual Y power proxies, optionally including the tandem sum."""
    option = ("cylinder_downstream_monitor_velocity_squared" if tandem
              else "cylinder_free_y_monitor_velocity_squared")
    if not (is_root and args.cylinder and args.cylinder_free_y_dof
            and getattr(args, option, False)
            and (not tandem or args.cylinder_downstream)):
        yield lambda: None
        return

    basename = "tandem_y_velocity_squared" if tandem else "y_velocity_squared"
    directory = split_run_results_dir(args.outdir) or args.outdir
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, basename + ".csv")
    header = (["t", "primary_velocity_y", "primary_velocity_y_squared",
               "downstream_velocity_y", "downstream_velocity_y_squared",
               "total_velocity_y_squared"] if tandem else
              ["t", "velocity_y", "velocity_y_squared"])
    append = resume and os.path.isfile(path)
    if append:
        _trim_velocity_history(path, header, solver.t)
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if not append:
            writer.writerow(header)

        def record():
            state = solver.ibm.first_free_y_circle_state(time=solver.t)
            velocity = float(state["velocity_y"])
            row = [solver.t, velocity, velocity ** 2]
            total = velocity ** 2
            if tandem:
                rear = solver.ibm.free_y_circle_state(1, time=solver.t)
                rear_velocity = float(rear["velocity_y"])
                total += rear_velocity ** 2
                row.extend([rear_velocity, rear_velocity ** 2, total])
            writer.writerow(row)
            stream.flush()
            return total

        yield record

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"  Y velocity squared saved to {path}; matplotlib unavailable, skipping plot.")
        return
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(data[:, 0], data[:, 2], label="Primary")
    if tandem:
        ax.plot(data[:, 0], data[:, 4], label="Downstream")
        ax.plot(data[:, 0], data[:, 5], label="Total", linestyle="--")
        ax.legend()
    ax.set(xlabel="Simulation time", ylabel=r"$\dot{y}^{2}$",
           title="Y velocity squared (mechanical power proxy)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    plot_path = os.path.join(directory, basename + ".png")
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"  Y velocity squared saved to {path} and {plot_path}")
