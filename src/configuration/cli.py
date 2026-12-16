"""CLI defaults, legacy compatibility and validation."""

import argparse
import os
from pathlib import Path

import numpy as np

from src.configuration import read_inputs
from src.configuration.legacy import ConfigParser
from src.geometry.setup import (
    _normalize_cylinder_experiment_mode,
    _normalize_cylinder_geometry_mode,
    _normalize_cylinder_rotation_mode,
    _normalize_cylinder_translation_mode,
    _resolve_downstream_cylinder_geometry,
)
from src.solver.boundary import BCType, FarfieldMode
from src.solver.grid import CartesianGrid, build_nonuniform_grid_metadata


SCRIPT_DIR = str(Path(__file__).resolve().parents[2])


def _normalize_bc_type(raw_value: str, default: str) -> str:
    value = str(raw_value).strip().lower()
    valid = {
        BCType.INFLOW,
        BCType.FARFIELD,
        BCType.OUTFLOW,
        BCType.WALL,
        BCType.PERIODIC,
    }
    return value if value in valid else default


def _normalize_farfield_mode(raw_value: str | None) -> str:
    value = FarfieldMode.DIRICHLET if raw_value is None else str(raw_value).strip().lower()
    return value if value in {FarfieldMode.DIRICHLET, FarfieldMode.NEUMANN} else FarfieldMode.DIRICHLET


def _experimental_default(exp_cfg: ConfigParser, enabled: bool, key: str, default, dtype):
    if not enabled:
        return default
    return exp_cfg.get(key, default, dtype)


def _parse_free_displacement_percent(value) -> float:
    text = str(value).strip().lower()
    if text in {"off", "none", "disabled", "disable", "false", "no"}:
        return float("inf")
    try:
        percent = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "expected a positive percent value or 'off'"
        ) from exc
    if percent <= 0.0:
        raise argparse.ArgumentTypeError(
            "expected a positive percent value or 'off'"
        )
    return percent


def _parse_free_positive_or_off(value) -> float:
    text = str(value).strip().lower()
    if text in {"off", "none", "disabled", "disable", "false", "no"}:
        return float("inf")
    try:
        value_float = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError(
            "expected a positive value or 'off'"
        ) from exc
    if value_float <= 0.0:
        raise argparse.ArgumentTypeError(
            "expected a positive value or 'off'"
        )
    return value_float


def _experimental_displacement_percent(
    exp_cfg: ConfigParser,
    enabled: bool,
    key: str,
    default: float,
) -> float:
    if not enabled:
        return default
    raw_value = exp_cfg.get(key, None, str)
    if raw_value is None:
        return default
    return _parse_free_displacement_percent(raw_value)


def _experimental_positive_or_off(
    exp_cfg: ConfigParser,
    enabled: bool,
    key: str,
    default: float,
) -> float:
    if not enabled:
        return default
    raw_value = exp_cfg.get(key, None, str)
    if raw_value is None:
        return default
    return _parse_free_positive_or_off(raw_value)


def _truncate_grid_metadata_y(metadata: dict, trim_cells: int) -> dict:
    """Return grid metadata with bottom/top y cells removed."""
    trim_cells = int(trim_cells)
    if trim_cells <= 0:
        return metadata

    yf = np.asarray(metadata["yf"], dtype=float)
    ny = int(metadata["ny"])
    if ny <= 2 * trim_cells:
        raise ValueError(
            f"Cannot truncate {trim_cells} y cells from both ends of ny={ny}"
        )

    trimmed_yf = yf[trim_cells:-trim_cells]
    grid = CartesianGrid(
        nx=int(metadata["nx"]),
        ny=int(trimmed_yf.size - 1),
        nz=int(metadata.get("nz", 1)),
        lx=float(metadata["lx"]),
        ly=float(trimmed_yf[-1] - trimmed_yf[0]),
        lz=float(metadata.get("lz", 1.0)),
        x_min=float(metadata.get("x_min", 0.0)),
        y_min=float(trimmed_yf[0]),
        z_min=float(metadata.get("z_min", 0.0)),
        xf=np.asarray(metadata["xf"], dtype=float),
        yf=trimmed_yf,
        zf=np.asarray(metadata["zf"], dtype=float) if "zf" in metadata else None,
    )
    truncated = grid.to_metadata()
    for key in (
        "grid_type",
        "beta_x",
        "beta_y",
        "nonuniform_mode",
        "uniform_x_start",
        "uniform_x_end",
        "uniform_y_start",
        "uniform_y_end",
        "band_start_x",
        "band_end_x",
        "band_start_y",
        "band_end_y",
    ):
        if key in metadata:
            truncated[key] = metadata[key]
    truncated["y_truncation_cells_each_end"] = trim_cells
    truncated["source_ny_before_y_truncation"] = ny
    truncated["source_y_min_before_y_truncation"] = float(metadata["y_min"])
    truncated["source_y_max_before_y_truncation"] = float(metadata["y_max"])
    truncated["dx"] = grid.dx_cells.copy()
    truncated["dy"] = grid.dy_cells.copy()
    return truncated


def _apply_y_truncation_to_args(args, parser) -> None:
    trim_cells = int(getattr(args, "truncate_y_cells", 0))
    args.y_truncation_enabled = False
    args.y_truncation_cells_each_end = 0
    args.source_ny_before_y_truncation = args.ny
    args.source_y_min_before_y_truncation = args.y_min
    args.source_y_max_before_y_truncation = args.y_max
    args.source_ly_before_y_truncation = args.ly

    if trim_cells < 0:
        parser.error("--truncate-y-cells must be non-negative")
    if trim_cells == 0:
        return
    if args.ny <= 2 * trim_cells:
        parser.error(
            f"--truncate-y-cells={trim_cells} requires ny > {2 * trim_cells}"
        )

    args.y_truncation_enabled = True
    args.y_truncation_cells_each_end = trim_cells
    args.source_ny_before_y_truncation = args.ny
    args.source_y_min_before_y_truncation = args.y_min
    args.source_y_max_before_y_truncation = args.y_max
    args.source_ly_before_y_truncation = args.ly

    if args.grid_type == "nonuniform":
        metadata = build_nonuniform_grid_metadata(
            nx=args.nx,
            ny=args.ny,
            lx=args.lx,
            ly=args.ly,
            beta_x=args.beta_x,
            beta_y=args.beta_y,
            x_min=args.x_min,
            y_min=args.y_min,
            uniform_x_start=args.uniform_x_start,
            uniform_x_end=args.uniform_x_end,
            uniform_y_start=args.uniform_y_start,
            uniform_y_end=args.uniform_y_end,
        )
        truncated = _truncate_grid_metadata_y(metadata, trim_cells)
        args._truncated_yf = np.asarray(truncated["yf"], dtype=float)
    else:
        yf = np.linspace(args.y_min, args.y_max, args.ny + 1)
        args._truncated_yf = yf[trim_cells:-trim_cells]

    args.ny = int(args._truncated_yf.size - 1)
    args.y_min = float(args._truncated_yf[0])
    args.y_max = float(args._truncated_yf[-1])
    args.ly = float(args.y_max - args.y_min)


def parse_args(inputs=None):
    """
    Parse command-line arguments and merge with config file.

    Command-line arguments take precedence over config file values.
    All paths default to the script directory to ensure consistent output location.
    """
    def str_to_bool(v):
        """Convert string to boolean."""
        if isinstance(v, bool):
            return v
        if v.lower() in ('yes', 'true', 't', 'y', '1'):
            return True
        elif v.lower() in ('no', 'false', 'f', 'n', '0'):
            return False
        else:
            raise argparse.ArgumentTypeError('Boolean value expected.')

    # Get the directory where this script is located
    default_outdir = os.path.join(SCRIPT_DIR, "output")

    p = argparse.ArgumentParser(description="2-D Navier-Stokes solver", allow_abbrev=False)
    try:
        args_pre, cfg, exp_cfg, post_cfg = inputs or read_inputs(None, Path(SCRIPT_DIR))
    except ValueError as exc:
        p.error(str(exc))
    experimental_config_enabled = exp_cfg.get(
        "enable_experimental_config",
        False,
        bool,
    )

    # Unified grid controls from config.txt.
    uniform_grid = cfg.get("uniform_grid", None, bool)
    if uniform_grid is None:
        grid_type_default = cfg.get("grid_type", "uniform", str)
    else:
        grid_type_default = "uniform" if uniform_grid else "nonuniform"

    beta_x_default = cfg.get("grid_beta_x", 2.0, float)
    beta_y_default = cfg.get("grid_beta_y", 2.0, float)
    uniform_x_start_default = cfg.get("grid_uniform_x_start", None, float)
    uniform_x_end_default = cfg.get("grid_uniform_x_end", None, float)
    uniform_y_start_default = cfg.get("grid_uniform_y_start", None, float)
    uniform_y_end_default = cfg.get("grid_uniform_y_end", None, float)

    # Now parse all arguments with defaults from config file
    p.add_argument("--backend", choices=("numpy", "openmp"), default=cfg.get("backend", "numpy"),
                   help="numerical backend (OpenMP requires python build_openmp.py)")
    p.add_argument("--threads", type=int, default=cfg.get("threads", None, int),
                   help="OpenMP threads (default: OMP_NUM_THREADS or 1)")
    p.add_argument("--pressure-backend", choices=("scipy", "pardiso"),
                   default=cfg.get("pressure_backend", "scipy"),
                   help="cached pressure direct solver (PARDISO requires oneMKL)")
    p.add_argument("--pressure-threads", type=int, default=cfg.get("pressure_threads", None, int),
                   help="PARDISO threads (defaults to the flow team or OMP_NUM_THREADS or 1)")
    p.add_argument("--openmp-stage", choices=("momentum", "full"), default=cfg.get("openmp_stage", "full"),
                   help="enable only the OpenMP flow kernels, or also moving-body IBM kernels")
    p.add_argument("--config", type=str, default=args_pre.config,
                   help="Path to configuration file")
    p.add_argument("--case", default=argparse.SUPPRESS, help="Case ID under cases/ or reference")
    p.add_argument("--study-config", action="append", default=[], help="TOML override, applied in order")
    p.add_argument("--experiment-config", type=str, default=args_pre.experiment_config,
                   help="Path to experimental cylinder configuration file")
    p.add_argument("--post-config", type=str, default=args_pre.post_config,
                   help="Path to post-processing configuration file")
    p.add_argument("--nx",       type=int,   default=cfg.get("nx", 64, int))
    p.add_argument("--ny",       type=int,   default=cfg.get("ny", 32, int))
    p.add_argument("--lx",       type=float, default=cfg.get("lx", 4.0, float))
    p.add_argument("--ly",       type=float, default=cfg.get("ly", 2.0, float))
    p.add_argument("--x-min",    type=float, default=cfg.get("x_min", None, float),
                   help="Domain lower bound in x (optional; defaults to 0)")
    p.add_argument("--x-max",    type=float, default=cfg.get("x_max", None, float),
                   help="Domain upper bound in x (optional; inferred from x_min+lx)")
    p.add_argument("--y-min",    type=float, default=cfg.get("y_min", None, float),
                   help="Domain lower bound in y (optional; defaults to 0)")
    p.add_argument("--y-max",    type=float, default=cfg.get("y_max", None, float),
                   help="Domain upper bound in y (optional; inferred from y_min+ly)")
    p.add_argument("--re",       type=float, default=cfg.get("re", 100.0, float),
                   help="Reynolds number (Re = U_inf * L / nu)")
    p.add_argument("--t_end",    type=float,
                   default=cfg.get("t_end", 5.0, float))
    p.add_argument("--cfl",      type=float,
                   default=cfg.get("cfl", 0.4, float))
    p.add_argument("--save_dt",  type=float,
                   default=cfg.get("save_dt", 0.5, float))
    p.add_argument("--outdir",   type=str,
                   default=cfg.get("outdir", default_outdir, str))
    p.add_argument("--results-dir", default=cfg.get("results_dir", None),
                   help="directory for automatic analysis reports and plots")
    p.add_argument("--resume-from", type=str, default=cfg.get("resume_from", "", str),
                   help="Resume from a saved snapshot path instead of starting from t=0")
    p.add_argument("--resume-latest", type=str_to_bool,
                   default=cfg.get("resume_latest", False, bool),
                   help="Resume from the latest snap_*.npz in --outdir")
    p.add_argument("--grid-type", type=str,
                   choices=["uniform", "nonuniform"],
                   default=grid_type_default,
                   help="Runtime grid type")
    p.add_argument("--beta-x", type=float,
                   default=beta_x_default,
                   help="x-direction center-density boost for nonuniform grid")
    p.add_argument("--beta-y", type=float,
                   default=beta_y_default,
                   help="y-direction center-density boost for nonuniform grid")
    p.add_argument("--uniform-x-start", type=float,
                   default=uniform_x_start_default,
                   help="Absolute x-start of the uniform core for nonuniform grids")
    p.add_argument("--uniform-x-end", type=float,
                   default=uniform_x_end_default,
                   help="Absolute x-end of the uniform core for nonuniform grids")
    p.add_argument("--uniform-y-start", type=float,
                   default=uniform_y_start_default,
                   help="Absolute y-start of the uniform core for nonuniform grids (use -a)")
    p.add_argument("--uniform-y-end", type=float,
                   default=uniform_y_end_default,
                   help="Absolute y-end of the uniform core for nonuniform grids (use +a)")
    p.add_argument("--cylinder", type=str_to_bool, default=cfg.get("cylinder", False, bool),
                   help="Add an immersed-boundary cylinder at the domain centre")
    p.add_argument("--cylinder-radius", type=float,
                   default=cfg.get("cylinder_radius", -1.0, float),
                   help="Cylinder radius in physical units (<=0 uses default ly/8)")
    p.add_argument("--cylinder-center-x", type=float,
                   default=cfg.get("cylinder_center_x", -1.0, float),
                   help="Cylinder center x-coordinate in physical units (<0 uses default lx/4)")
    p.add_argument("--cylinder-center-y", type=float,
                   default=cfg.get("cylinder_center_y", -1.0, float),
                   help="Cylinder center y-coordinate in physical units (<0 uses default ly/2)")
    p.add_argument("--cylinder-downstream", type=str_to_bool,
                   default=_experimental_default(
                       exp_cfg, experimental_config_enabled,
                       "cylinder_downstream", False, bool),
                   help="Add an equal-diameter downstream cylinder; free-y motion applies to both bodies")
    p.add_argument("--cylinder-downstream-spacing-ratio", type=float,
                   default=_experimental_default(
                       exp_cfg, experimental_config_enabled,
                       "cylinder_downstream_spacing_ratio", 3.0, float),
                   help="Downstream center-to-center spacing L/D (must exceed 1)")
    p.add_argument("--cylinder-free-y-dof", type=str_to_bool,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_dof",
                       False,
                       bool,
                   ),
                   help=(
                       "Experimental option: request one-degree-of-freedom "
                       "transverse cylinder motion for VIV studies"
                   ))
    p.add_argument("--cylinder-downstream-monitor-velocity-squared", type=str_to_bool,
                   default=_experimental_default(
                       exp_cfg, experimental_config_enabled,
                       "cylinder_downstream_monitor_velocity_squared", False, bool),
                   help="Record and plot both tandem cylinders' Y velocity squared and their sum")
    p.add_argument("--cylinder-free-y-monitor-velocity-squared", type=str_to_bool,
                   default=_experimental_default(
                       exp_cfg, experimental_config_enabled,
                       "cylinder_free_y_monitor_velocity_squared", False, bool),
                   help="Record free-y velocity squared every step and save a power-proxy plot")
    p.add_argument("--cylinder-free-x-dof", type=str_to_bool,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_dof",
                       False,
                       bool,
                   ),
                   help=(
                       "Experimental option: request free streamwise cylinder "
                       "motion with the spring-mass-damper model"
                   ))
    p.add_argument("--cylinder-free-x-mass", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_mass",
                       100.0,
                       float,
                   ),
                   help="Mass for the experimental free-x cylinder oscillator")
    p.add_argument("--cylinder-free-x-damping", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_damping",
                       5.0,
                       float,
                   ),
                   help="Damping coefficient for the experimental free-x cylinder oscillator")
    p.add_argument("--cylinder-free-x-stiffness", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_stiffness",
                       20.0,
                       float,
                   ),
                   help="Spring stiffness for the experimental free-x cylinder oscillator")
    p.add_argument("--cylinder-free-x-initial-velocity", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_initial_velocity",
                       0.0,
                       float,
                   ),
                   help="Initial streamwise velocity for the experimental free-x cylinder oscillator")
    p.add_argument("--cylinder-free-x-force-relaxation", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_force_relaxation",
                       0.05,
                       float,
                   ),
                   help="Exponential relaxation factor applied to the IBM drag force")
    p.add_argument("--cylinder-free-x-max-displacement-percent",
                   type=_parse_free_displacement_percent,
                   default=_experimental_displacement_percent(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_max_displacement_percent",
                       25.0,
                   ),
                   help=(
                       "Maximum free-x displacement as percent of cylinder "
                       "diameter, or 'off' to disable the displacement clamp"
                   ))
    p.add_argument("--cylinder-free-x-max-speed",
                   type=_parse_free_positive_or_off,
                   default=_experimental_positive_or_off(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_max_speed",
                       0.25,
                   ),
                   help=(
                       "Maximum absolute streamwise speed for the free-x "
                       "body, or 'off' to disable the speed clamp"
                   ))
    p.add_argument("--cylinder-free-x-release-time", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_x_release_time",
                       0.0,
                       float,
                   ),
                   help=(
                       "Simulation time when free-x motion is released "
                       "(0 releases immediately)"
                   ))
    p.add_argument("--cylinder-free-y-mass", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_mass",
                       100.0,
                       float,
                   ),
                   help="Mass for the experimental free-y cylinder oscillator")
    p.add_argument("--cylinder-free-y-damping", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_damping",
                       5.0,
                       float,
                   ),
                   help="Damping coefficient for the experimental free-y cylinder oscillator")
    p.add_argument("--cylinder-free-y-stiffness", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_stiffness",
                       20.0,
                       float,
                   ),
                   help="Spring stiffness for the experimental free-y cylinder oscillator")
    p.add_argument("--cylinder-free-y-initial-velocity", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_initial_velocity",
                       0.0,
                       float,
                   ),
                   help="Initial transverse velocity for the experimental free-y cylinder oscillator")
    p.add_argument("--cylinder-free-y-force-relaxation", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_force_relaxation",
                       0.05,
                       float,
                   ),
                   help="Exponential relaxation factor applied to the IBM lift force")
    p.add_argument("--cylinder-free-y-max-displacement-percent",
                   type=_parse_free_displacement_percent,
                   default=_experimental_displacement_percent(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_max_displacement_percent",
                       25.0,
                   ),
                   help=(
                       "Maximum free-y displacement as percent of cylinder "
                       "diameter, or 'off' to disable the displacement clamp"
                   ))
    p.add_argument("--cylinder-free-y-max-speed",
                   type=_parse_free_positive_or_off,
                   default=_experimental_positive_or_off(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_max_speed",
                       0.25,
                   ),
                   help=(
                       "Maximum absolute transverse speed for the free-y "
                       "body, or 'off' to disable the speed clamp"
                   ))
    p.add_argument("--cylinder-free-y-release-time", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_y_release_time",
                       0.0,
                       float,
                   ),
                   help=(
                       "Simulation time when free-y motion is released "
                       "(0 releases immediately)"
                   ))
    p.add_argument("--cylinder-free-theta-dof", type=str_to_bool,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_dof",
                       False,
                       bool,
                   ),
                   help="Experimental option: request free angular cylinder motion")
    p.add_argument("--cylinder-free-theta-inertia", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_inertia",
                       10.0,
                       float,
                   ),
                   help="Moment of inertia for the experimental angular oscillator")
    p.add_argument("--cylinder-free-theta-damping", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_damping",
                       1.0,
                       float,
                   ),
                   help="Angular damping coefficient for the experimental oscillator")
    p.add_argument("--cylinder-free-theta-stiffness", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_stiffness",
                       5.0,
                       float,
                   ),
                   help="Torsional spring stiffness for the experimental oscillator")
    p.add_argument("--cylinder-free-theta-initial-angle-deg", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_initial_angle_deg",
                       0.0,
                       float,
                   ),
                   help="Initial angular displacement in degrees")
    p.add_argument("--cylinder-free-theta-initial-angular-velocity", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_initial_angular_velocity",
                       0.0,
                       float,
                   ),
                   help="Initial angular velocity for the free-theta cylinder")
    p.add_argument("--cylinder-free-theta-moment-relaxation", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_moment_relaxation",
                       0.05,
                       float,
                   ),
                   help="Exponential relaxation factor applied to the IBM moment")
    p.add_argument("--cylinder-free-theta-max-angle-deg",
                   type=_parse_free_positive_or_off,
                   default=_experimental_positive_or_off(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_max_angle_deg",
                       45.0,
                   ),
                   help=(
                       "Maximum absolute angular displacement in degrees, "
                       "or 'off' to disable the angle clamp"
                   ))
    p.add_argument("--cylinder-free-theta-max-angular-speed",
                   type=_parse_free_positive_or_off,
                   default=_experimental_positive_or_off(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_free_theta_max_angular_speed",
                       1.0,
                   ),
                   help=(
                       "Maximum absolute angular speed for the free-theta "
                       "body, or 'off' to disable the speed clamp"
                   ))
    p.add_argument("--cylinder-experiment", type=str,
                   choices=[
                       "circle",
                       "top-indent",
                       "square",
                       "airfoil",
                       "polygon",
                   ],
                   default=_normalize_cylinder_experiment_mode(
                       _experimental_default(
                           exp_cfg,
                           experimental_config_enabled,
                           "cylinder_experiment",
                           "circle",
                           str,
                       )),
                   help="High-level experimental cylinder mode")
    p.add_argument("--cylinder-geometry-mode", type=str,
                   choices=[
                       "circle",
                       "circle-with-top-indent",
                       "square",
                       "airfoil",
                       "polygon",
                   ],
                   default=_normalize_cylinder_geometry_mode(
                       (
                           _experimental_default(
                               exp_cfg,
                               experimental_config_enabled,
                               "cylinder_geometry_mode",
                               None,
                               str,
                           )
                           or _experimental_default(
                               exp_cfg,
                               experimental_config_enabled,
                               "ibm_shape",
                               "circle",
                               str,
                           )
                       )),
                   help="Cylinder geometry mode")
    p.add_argument("--ibm-shape", type=str,
                   choices=[
                       "circle",
                       "circle-with-top-indent",
                       "square",
                       "airfoil",
                       "polygon",
                   ],
                   default=_normalize_cylinder_geometry_mode(
                       (
                           _experimental_default(
                               exp_cfg,
                               experimental_config_enabled,
                               "cylinder_geometry_mode",
                               None,
                               str,
                           )
                           or _experimental_default(
                               exp_cfg,
                               experimental_config_enabled,
                               "ibm_shape",
                               "circle",
                               str,
                           )
                       )),
                   help="Immersed-body shape")
    p.add_argument("--cylinder-indent-width", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_indent_width",
                       0.0,
                       float,
                   ),
                   help="Width of the rectangular top indent for circle-with-top-indent")
    p.add_argument("--cylinder-indent-depth", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "cylinder_indent_depth",
                       0.0,
                       float,
                   ),
                   help="Depth of the rectangular top indent for circle-with-top-indent")
    foil_defaults = dict(profile="legacy", pivot=.25, points=101, heave=0.,
                         pitch_deg=0., frequency=0., heave_phase_deg=0.,
                         pitch_phase_deg=0., ramp=0., mode="sinusoidal",
                         slot_amplitude=0., slot_center=.35, slot_width=.3,
                         slot_side="upper", slot_frequency=0., slot_phase_deg=0.,
                         slot_ramp=0., max_dt=0.)
    for name, default in foil_defaults.items():
        key = "airfoil_" + name
        dtype = type(default)
        p.add_argument("--"+key.replace("_", "-"), type=dtype,
                       default=_experimental_default(exp_cfg, experimental_config_enabled,
                                                     key, default, dtype))
    p.add_argument("--airfoil-chord", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "airfoil_chord",
                       -1.0,
                       float,
                   ),
                   help="NACA 00xx airfoil chord length (<=0 uses cylinder diameter)")
    p.add_argument("--airfoil-thickness-percent", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "airfoil_thickness_percent",
                       12.0,
                       float,
                   ),
                   help="NACA 00xx maximum thickness as percent of chord")
    p.add_argument("--airfoil-angle-deg", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "airfoil_angle_deg",
                       0.0,
                       float,
                   ),
                   help="Airfoil angle of attack in degrees")
    p.add_argument("--polygon-points", type=str,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "polygon_points",
                       "",
                       str,
                   ),
                   help="Body-local polygon vertices as 'x,y; x,y; x,y'")
    p.add_argument("--polygon-angle-deg", type=float,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "polygon_angle_deg",
                       0.0,
                       float,
                   ),
                   help="Initial orientation for polygon body vertices")
    p.add_argument("--surface-sample-offset-factor", type=float,
                   default=post_cfg.get(
                       "surface_force_sample_offset_factor", 0.5, float),
                   help=(
                       "Surface-force contour offset in local grid spacings "
                       "for pressure/viscous post-processing"
                   ))
    p.add_argument("--truncate-y-cells", type=int,
                   default=_experimental_default(
                       exp_cfg,
                       experimental_config_enabled,
                       "truncate_y_cells",
                       0,
                       int,
                   ),
                   help=(
                       "Experimental option: drop this many cells from both "
                       "the bottom and top of the y-domain before running"
                   ))
    p.add_argument("--re-is-cylinder-based", type=str_to_bool,
                   default=cfg.get("re_is_cylinder_based", True, bool),
                   help="Interpret --re as Re_D based on cylinder diameter when cylinder is enabled")
    p.add_argument("--cylinder-rotation-mode", type=str,
                   choices=["stationary", "oscillatory", "constant"],
                   default=_normalize_cylinder_rotation_mode(
                       cfg.get("cylinder_rotation_mode", "stationary", str)),
                   help="Cylinder wall-motion mode")
    p.add_argument("--cylinder-rotation-amplitude", type=float,
                   default=cfg.get("cylinder_rotation_amplitude", 0.0, float),
                   help="Angular velocity for constant rotation, or amplitude for oscillatory rotation")
    p.add_argument("--cylinder-rotation-frequency", type=float,
                   default=cfg.get("cylinder_rotation_frequency", 0.0, float),
                   help="Oscillation frequency for cylinder rotation")
    p.add_argument("--cylinder-rotation-phase-deg", type=float,
                   default=cfg.get("cylinder_rotation_phase_deg", 0.0, float),
                   help="Phase offset in degrees for oscillatory cylinder rotation")
    translation_amplitude_percent_default = cfg.get(
        "cylinder_translation_amplitude_percent", 10.0, float
    )
    p.add_argument("--cylinder-translation-mode", type=str,
                   choices=[
                       "stationary",
                       "oscillatory-x",
                       "oscillatory-y",
                       "oscillatory-xy",
                   ],
                   default=_normalize_cylinder_translation_mode(
                       cfg.get("cylinder_translation_mode", "stationary", str)),
                   help="Non-rotating cylinder translation mode")
    p.add_argument("--cylinder-translation-amplitude-percent", type=float,
                   default=translation_amplitude_percent_default,
                   help="Default translation amplitude as percent of cylinder diameter")
    p.add_argument("--cylinder-translation-x-percent", type=float,
                   default=cfg.get(
                       "cylinder_translation_x_percent",
                       translation_amplitude_percent_default,
                       float,
                   ),
                   help="Left/right translation amplitude as percent of cylinder diameter")
    p.add_argument("--cylinder-translation-y-percent", type=float,
                   default=cfg.get(
                       "cylinder_translation_y_percent",
                       translation_amplitude_percent_default,
                       float,
                   ),
                   help="Up/down translation amplitude as percent of cylinder diameter")
    p.add_argument("--cylinder-translation-frequency", type=float,
                   default=cfg.get("cylinder_translation_frequency", 0.0, float),
                   help="Oscillation frequency for cylinder translation")
    p.add_argument("--cylinder-translation-phase-deg", type=float,
                   default=cfg.get("cylinder_translation_phase_deg", 0.0, float),
                   help="Phase offset in degrees for oscillatory cylinder translation")
    p.add_argument("--plot",     type=str_to_bool, default=post_cfg.get("plot", False, bool),
                   help="Save the standard end-of-run result figure")
    p.add_argument("--auto-generate-grid-spacing", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_grid_spacing", False, bool),
                   help="Automatically save the grid spacing/concentration figure after the run")
    p.add_argument("--auto-generate-coeff-history", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_coeff_history", False, bool),
                   help="Automatically save the drag/lift coefficient history figure after the run")
    p.add_argument("--auto-generate-aero-report", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_aero_report", False, bool),
                   help="Automatically save the aerodynamic report after the run")
    p.add_argument("--auto-include-harvested-power", type=str_to_bool,
                   default=post_cfg.get("auto_include_harvested_power", False, bool),
                   help="Include free-Y damper power and integrated energy in the aerodynamic report")
    p.add_argument("--auto-harvested-power-t-min", type=float,
                   default=post_cfg.get("auto_harvested_power_t_min", None, float),
                   help="Earliest simulation time for harvested-power statistics")
    p.add_argument("--auto-generate-shedding-spectrum", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_shedding_spectrum", False, bool),
                   help="Automatically save the Fourier energy spectrum of C_l")
    p.add_argument("--auto-generate-y-oscillation-strouhal", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_y_oscillation_strouhal", False, bool),
                   help=(
                       "Automatically plot body y-oscillation frequency "
                       "against lift Strouhal number"
                   ))
    p.add_argument("--auto-generate-drag-decomposition", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_drag_decomposition", False, bool),
                   help=(
                       "Automatically save pressure and viscous drag/lift "
                       "component histories"
                   ))
    p.add_argument("--auto-generate-drag-decomposition-plot", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_drag_decomposition_plot", False, bool),
                   help=(
                       "Automatically save a pressure/viscous force "
                       "decomposition figure"
                   ))
    p.add_argument("--auto-generate-pressure-coefficient-theta", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_pressure_coefficient_theta", False, bool),
                   help="Automatically save C_p(theta) CSV and PNG from the latest snapshot")
    p.add_argument("--auto-generate-time-averaged-fields", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_time_averaged_fields", False, bool),
                   help="Automatically save time-averaged mean/RMS fields from output snapshots")
    p.add_argument("--auto-generate-time-averaged-plots", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_time_averaged_plots", False, bool),
                   help="Automatically save a readable PNG summary of the time-averaged fields")
    p.add_argument("--auto-generate-ibm-forcing", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_ibm_forcing", False, bool),
                   help="Automatically save a plot of IBM forcing components/magnitude")
    p.add_argument("--auto-generate-vorticity-video", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_vorticity_video", False, bool),
                   help="Automatically save an animated vorticity GIF from output snapshots")
    p.add_argument("--auto-generate-restart-interpolation", type=str_to_bool,
                   default=post_cfg.get(
                       "auto_generate_restart_interpolation", False, bool),
                   help="Automatically interpolate the latest snapshot onto a finer restart grid")
    p.add_argument("--restart-interpolation-method", type=str,
                   choices=["linear", "cubic", "cubic-spline", "cubic_spline", "spline"],
                   default=post_cfg.get(
                       "restart_interpolation_method", "linear", str),
                   help="Interpolation method for automatic restart generation")
    p.add_argument("--restart-interpolation-nx", type=int,
                   default=post_cfg.get("restart_interpolation_nx", 0, int),
                   help="Target restart-grid x cells; <=0 uses 2*nx")
    p.add_argument("--restart-interpolation-ny", type=int,
                   default=post_cfg.get("restart_interpolation_ny", 0, int),
                   help="Target restart-grid y cells; <=0 uses 2*ny")
    p.add_argument("--restart-interpolation-outdir", type=str,
                   default=post_cfg.get(
                       "restart_interpolation_outdir", "restart_output", str),
                   help="Directory for automatic interpolated restart output")
    p.add_argument("--restart-interpolation-filename", type=str,
                   default=post_cfg.get(
                       "restart_interpolation_filename", "restart_fine.npz", str),
                   help="Filename for automatic interpolated restart snapshot")
    p.add_argument("--restart-interpolation-write-grid", type=str_to_bool,
                   default=post_cfg.get(
                       "restart_interpolation_write_grid", True, bool),
                   help="Write matching prepared-grid metadata with the restart snapshot")
    p.add_argument("--auto-vorticity-video-frame-stride", type=int,
                   default=post_cfg.get(
                       "auto_vorticity_video_frame_stride", 1, int),
                   help="Use every nth snapshot when auto-generating the vorticity GIF")
    p.add_argument("--draw-cylinder-overlay", type=str_to_bool,
                   default=post_cfg.get("draw_cylinder_overlay", True, bool),
                   help="Draw the cylinder/body outline on generated flow plots and GIFs")
    p.add_argument("--verbose",  type=str_to_bool, default=cfg.get("verbose", True, bool),
                   help="Print periodic diagnostics during the time loop")

    # Boundary condition configuration
    p.add_argument("--bc-left", type=str,
                   default=cfg.get("bc_left", BCType.INFLOW, str),
                   help="Left boundary type: inflow/farfield/outflow/wall/periodic")
    p.add_argument("--bc-right", type=str,
                   default=cfg.get("bc_right", BCType.OUTFLOW, str),
                   help="Right boundary type: inflow/farfield/outflow/wall/periodic")
    p.add_argument("--bc-bottom", type=str,
                   default=cfg.get("bc_bottom", BCType.WALL, str),
                   help="Bottom boundary type: inflow/farfield/outflow/wall/periodic")
    p.add_argument("--bc-top", type=str,
                   default=cfg.get("bc_top", BCType.WALL, str),
                   help="Top boundary type: inflow/farfield/outflow/wall/periodic")
    p.add_argument("--inflow-u", type=float,
                   default=cfg.get("inflow_u", 1.0, float),
                   help="Inflow/farfield x-velocity component")
    p.add_argument("--inflow-v", type=float,
                   default=cfg.get("inflow_v", 0.0, float),
                   help="Inflow/farfield y-velocity component")
    p.add_argument("--initial-v-perturbation-percent", type=float,
                   default=cfg.get("initial_v_perturbation_percent", 0.0, float),
                   help="One-time initial y-velocity perturbation as a percent of inflow_u")
    p.add_argument("--inflow-w", type=float,
                   default=cfg.get("inflow_w", 0.0, float),
                   help="Inflow/farfield z-velocity component for 3-D")
    p.add_argument("--farfield-mode", type=str,
                   default=_normalize_farfield_mode(
                       cfg.get("farfield_mode", FarfieldMode.DIRICHLET, str)),
                   help="Farfield enforcement: dirichlet or neumann")
    p.add_argument("--wall-slip-mode", type=str,
                   default=cfg.get("wall_slip_mode", "no-slip", str),
                   help="Wall tangential model: no-slip or free-slip")
    p.add_argument("--wall-penetration", type=str_to_bool,
                   default=cfg.get("wall_penetration", False, bool),
                   help="Allow non-zero wall-normal velocity on wall boundaries")
    p.add_argument("--wall-normal-velocity", type=float,
                   default=cfg.get("wall_normal_velocity", 0.0, float),
                   help="Wall-normal velocity used when wall_penetration=true")
    p.add_argument("--outflow-mode", type=str,
                   default=cfg.get("outflow_mode", "convective", str),
                   help="Outflow update mode: convective or zero-gradient")
    p.add_argument("--outflow-speed", type=float,
                   default=cfg.get("outflow_speed", 1.0, float),
                   help="Convective outflow wave speed")
    p.add_argument("--auto-coeff-t-min", type=float,
                   default=post_cfg.get("auto_coeff_t_min", 0.5, float),
                   help="Minimum time used when auto-generating coefficient history")
    p.add_argument("--auto-aero-t-min", type=float,
                   default=post_cfg.get("auto_aero_t_min", 1.0, float),
                   help="Minimum time used for auto-generated aerodynamic frequency analysis")
    p.add_argument("--auto-shedding-spectrum-t-min", type=float,
                   default=post_cfg.get(
                       "auto_shedding_spectrum_t_min",
                       post_cfg.get("auto_aero_t_min", 1.0, float),
                       float,
                   ),
                   help="Minimum time used for the auto-generated Fourier shedding spectrum")
    p.add_argument("--auto-shedding-spectrum-window", type=str.lower,
                   choices=("none", "hann", "hanning"),
                   default=post_cfg.get("auto_shedding_spectrum_window", "none", str),
                   help="Taper applied to each Fourier segment: none or hann (hanning)")
    p.add_argument("--auto-shedding-spectrum-num-windows", type=int,
                   default=post_cfg.get("auto_shedding_spectrum_num_windows", 1, int),
                   help="Number of non-overlapping Fourier segments to average (>= 1)")
    p.add_argument("--auto-aero-stats-t-min", type=float,
                   default=post_cfg.get(
                       "auto_aero_stats_t_min",
                       post_cfg.get("auto_aero_t_min", 1.0, float),
                       float,
                   ),
                   help="Minimum time used for auto-generated drag/lift statistics")
    args = p.parse_args()
    vars(args).pop("case", None)

    if args.auto_shedding_spectrum_window not in ("none", "hann", "hanning"):
        p.error("auto_shedding_spectrum_window must be none, hann, or hanning")
    if args.auto_shedding_spectrum_num_windows < 1:
        p.error("auto_shedding_spectrum_num_windows must be >= 1")

    args.x_min = 0.0 if args.x_min is None else float(args.x_min)
    args.y_min = 0.0 if args.y_min is None else float(args.y_min)

    if args.x_max is None:
        args.x_max = args.x_min + float(args.lx)
    else:
        args.x_max = float(args.x_max)
    if args.y_max is None:
        args.y_max = args.y_min + float(args.ly)
    else:
        args.y_max = float(args.y_max)

    if not args.x_max > args.x_min:
        p.error("Require x_max > x_min")
    if not args.y_max > args.y_min:
        p.error("Require y_max > y_min")
    args.restart_interpolation_method = str(
        args.restart_interpolation_method
    ).strip().lower().replace("_", "-")
    if args.restart_interpolation_method in {"cubic-spline", "spline"}:
        args.restart_interpolation_method = "cubic"
    if args.restart_interpolation_method not in {"linear", "cubic"}:
        p.error("--restart-interpolation-method must be linear or cubic")
    if args.restart_interpolation_nx < 0:
        p.error("--restart-interpolation-nx must be non-negative")
    if args.restart_interpolation_ny < 0:
        p.error("--restart-interpolation-ny must be non-negative")
    if not str(args.restart_interpolation_filename).strip():
        p.error("--restart-interpolation-filename must not be empty")
    if (args.uniform_x_start is None) != (args.uniform_x_end is None):
        p.error("Provide both --uniform-x-start and --uniform-x-end, or neither")
    if (args.uniform_y_start is None) != (args.uniform_y_end is None):
        p.error("Provide both --uniform-y-start and --uniform-y-end, or neither")
    if args.grid_type == "nonuniform":
        if args.uniform_x_start is None or args.uniform_y_start is None:
            p.error(
                "nonuniform grids require explicit --uniform-x-* and --uniform-y-* bounds")

    args.lx = float(args.x_max - args.x_min)
    args.ly = float(args.y_max - args.y_min)
    args.nonuniform_mode = "center-uniform"
    if args.airfoil_max_dt < 0:
        p.error("airfoil_max_dt must be nonnegative")
    if args.airfoil_profile == "legacy":
        for name, default in foil_defaults.items():
            key = "airfoil_" + name
            if getattr(args, key) != default:
                p.error(f"{key} requires airfoil_profile = closed")
            delattr(args, key)
    args.experimental_config_enabled = bool(experimental_config_enabled)
    _apply_y_truncation_to_args(args, p)
    try:
        _resolve_downstream_cylinder_geometry(args)
    except ValueError as exc:
        p.error(str(exc))
    return args
