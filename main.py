"""Run the 2-D MAC solver and coordinate checkpoints, reports, and plots.

Use --case for repository cases, --config for TOML or legacy TXT, and
--study-config for ordered TOML overrides. See docs/CONFIGURATION.md.
"""

import argparse
from pathlib import Path

from src.configuration import read_inputs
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

from analysis.single.automatic import generate_outputs
from analysis.visualization.geometry import (
    _airfoil_outline_points, _plot_grid, _plot_ibm_outline, _plot_results,
)
from analysis.visualization.viewer import plot_coeff_history
from src.configuration.cli import _apply_y_truncation_to_args, parse_args
from src.geometry.setup import (
    _normalize_cylinder_experiment_mode, _normalize_cylinder_geometry_mode,
    _normalize_cylinder_translation_mode, _parse_polygon_points,
    _resolve_cylinder_translation, _resolve_downstream_cylinder_geometry,
    _resolve_experiment_overrides,
)
from src.run_output import record_run, route_outputs
from src.solver import FractionalStepSolver
from src.solver.checkpoints import _latest_snapshot_path, _resolve_resume_snapshot
from src.solver.runtime_grid import get_runtime_grid, prepare_nonuniform_grid, prepare_uniform_grid
from src.solver.simulation import simulate


RESULTS_DIR = str(Path(__file__).resolve().parent / "results")


def _plot_auto_coeff_history(aero_series_path, settled_t_min, save_name="coeff_history.png"):
    plot_coeff_history(
        aero_series_path,
        save_name=save_name,
        coeff_t_min=0.0,
        settled_coeff_t_min=settled_t_min,
        results_dir=str(Path(aero_series_path).parent),
    )


def _run_auto_outputs(grid, args):
    generate_outputs(grid, args, _plot_auto_coeff_history)


def run(args, grid=None, grid_loaded_from_file=False):
    def finish(solver, runtime_grid, options):
        if not getattr(options, "results_dir", None):
            options.results_dir = RESULTS_DIR
        _run_auto_outputs(runtime_grid, options)
        if options.plot:
            _plot_results(solver, runtime_grid, options)

    return simulate(args, grid, grid_loaded_from_file, on_complete=finish)


def execute(args):
    """Record one invocation, including restarts and campaign runs."""
    with record_run(args) as record:
        grid, loaded = get_runtime_grid(args)
        solver = run(args, grid=grid, grid_loaded_from_file=loaded)
        record["final_time"] = float(solver.t)
        return solver


if __name__ == "__main__":
    args = parse_args(_inputs)
    route_outputs(args, _inputs[0], Path(__file__).resolve().parent)
    execute(args)
