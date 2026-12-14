"""Prepared grid generation, validation and reuse."""

import os

import numpy as np

from src.configuration.cli import _truncate_grid_metadata_y
from src.geometry.setup import _expected_nonuniform_band
from src.io_utils import (
    load_grid_metadata_dict,
    load_prepared_grid,
    save_grid_metadata,
    save_grid_metadata_dict,
    split_run_results_dir,
)
from src.solver.grid import CartesianGrid, build_nonuniform_grid_metadata


def _grid_metadata_path(args) -> str:
    name = "uniform_grid.npz" if args.grid_type == "uniform" else "nonuniform_grid.npz"
    return os.path.join(split_run_results_dir(args.outdir) or args.outdir, name)


def _grid_matches_args(metadata: dict, grid, args) -> bool:
    metadata_type = str(metadata.get("grid_type", "uniform")).strip().lower()
    meta_lx = float(metadata.get("lx", grid.lx))
    meta_ly = float(metadata.get("ly", grid.ly))
    meta_x_min = float(metadata.get("x_min", 0.0))
    meta_y_min = float(metadata.get("y_min", 0.0))
    meta_x_max = float(metadata.get("x_max", meta_x_min + meta_lx))
    meta_y_max = float(metadata.get("y_max", meta_y_min + meta_ly))

    return (
        grid.nx == args.nx and
        grid.ny == args.ny and
        np.isclose(grid.lx, args.lx) and
        np.isclose(grid.ly, args.ly) and
        np.isclose(meta_x_min, args.x_min) and
        np.isclose(meta_x_max, args.x_max) and
        np.isclose(meta_y_min, args.y_min) and
        np.isclose(meta_y_max, args.y_max) and
        ((args.grid_type == "uniform" and grid.is_uniform and metadata_type == "uniform") or (
            args.grid_type == "nonuniform" and not grid.is_uniform and metadata_type == "nonuniform"))
    )


def _nonuniform_metadata_matches_args(metadata: dict, args) -> bool:
    # Only accept nonuniform files built with the current center-uniform scheme.
    mode = str(metadata.get("nonuniform_mode", "")).strip().lower()
    if mode != "center-uniform":
        return False

    band_start_x, band_end_x, band_start_y, band_end_y = _expected_nonuniform_band(
        args)
    common_matches = (
        np.isclose(float(metadata.get("beta_x", np.nan)), float(args.beta_x)) and
        np.isclose(float(metadata.get("beta_y", np.nan)), float(args.beta_y)) and
        np.isclose(float(metadata.get("band_start_x", np.nan)), float(band_start_x)) and
        np.isclose(float(metadata.get("band_end_x", np.nan)), float(band_end_x)) and
        np.isclose(float(metadata.get("band_start_y", np.nan)), float(band_start_y)) and
        np.isclose(float(metadata.get("band_end_y", np.nan)),
                   float(band_end_y))
    )
    if not common_matches:
        return False

    def _both_nan_or_close(a: float, b: float) -> bool:
        return (np.isnan(a) and np.isnan(b)) or np.isclose(a, b)

    meta_uniform_x_start = metadata.get("uniform_x_start", np.nan)
    meta_uniform_x_end = metadata.get("uniform_x_end", np.nan)
    meta_uniform_y_start = metadata.get("uniform_y_start", np.nan)
    meta_uniform_y_end = metadata.get("uniform_y_end", np.nan)

    expected_uniform_x_start = np.nan if args.uniform_x_start is None else float(
        args.uniform_x_start)
    expected_uniform_x_end = np.nan if args.uniform_x_end is None else float(
        args.uniform_x_end)
    expected_uniform_y_start = np.nan if args.uniform_y_start is None else float(
        args.uniform_y_start)
    expected_uniform_y_end = np.nan if args.uniform_y_end is None else float(
        args.uniform_y_end)

    return (
        _both_nan_or_close(float(meta_uniform_x_start), expected_uniform_x_start) and
        _both_nan_or_close(float(meta_uniform_x_end), expected_uniform_x_end) and
        _both_nan_or_close(float(meta_uniform_y_start), expected_uniform_y_start) and
        _both_nan_or_close(float(meta_uniform_y_end), expected_uniform_y_end)
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def prepare_uniform_grid(args):
    """Build the runtime grid and write its metadata before the solver starts."""
    yf = getattr(args, "_truncated_yf", None)
    grid = CartesianGrid(
        nx=args.nx,
        ny=args.ny,
        lx=args.lx,
        ly=args.ly,
        x_min=args.x_min,
        y_min=args.y_min,
        yf=yf,
    )
    os.makedirs(args.outdir, exist_ok=True)
    if getattr(args, "y_truncation_enabled", False):
        metadata = grid.to_metadata()
        metadata["y_truncation_cells_each_end"] = int(args.y_truncation_cells_each_end)
        metadata["source_ny_before_y_truncation"] = int(
            args.source_ny_before_y_truncation
        )
        metadata["source_y_min_before_y_truncation"] = float(
            args.source_y_min_before_y_truncation
        )
        metadata["source_y_max_before_y_truncation"] = float(
            args.source_y_max_before_y_truncation
        )
        save_grid_metadata_dict(_grid_metadata_path(args), metadata)
    else:
        save_grid_metadata(_grid_metadata_path(args), grid)
    return grid


def prepare_nonuniform_grid(args):
    """Build the runtime non-uniform grid and write its metadata before startup."""
    source_ny = int(getattr(args, "source_ny_before_y_truncation", args.ny))
    source_y_min = float(getattr(args, "source_y_min_before_y_truncation", args.y_min))
    source_ly = float(getattr(args, "source_ly_before_y_truncation", args.ly))
    metadata = build_nonuniform_grid_metadata(
        nx=args.nx,
        ny=source_ny,
        lx=args.lx,
        ly=source_ly,
        beta_x=args.beta_x,
        beta_y=args.beta_y,
        x_min=args.x_min,
        y_min=source_y_min,
        uniform_x_start=args.uniform_x_start,
        uniform_x_end=args.uniform_x_end,
        uniform_y_start=args.uniform_y_start,
        uniform_y_end=args.uniform_y_end,
    )
    if getattr(args, "y_truncation_enabled", False):
        metadata = _truncate_grid_metadata_y(
            metadata,
            int(args.y_truncation_cells_each_end),
        )
    os.makedirs(args.outdir, exist_ok=True)
    save_grid_metadata_dict(_grid_metadata_path(args), metadata)
    return CartesianGrid.from_metadata(metadata)


def get_runtime_grid(args):
    """Load a pre-generated runtime grid when available, otherwise create one."""
    grid_path = _grid_metadata_path(args)
    if os.path.exists(grid_path):
        try:
            metadata = load_grid_metadata_dict(grid_path)
            grid = load_prepared_grid(grid_path)
            if _grid_matches_args(metadata, grid, args):
                if args.grid_type == "nonuniform" and not _nonuniform_metadata_matches_args(metadata, args):
                    print(
                        "Warning: Prepared nonuniform grid metadata does not match "
                        "requested beta/core settings; regenerating grid."
                    )
                else:
                    return grid, True
        except (ValueError, OSError, KeyError) as exc:
            print(
                f"Warning: Ignoring incompatible prepared grid at {grid_path}: {exc}"
            )
    if args.grid_type == "nonuniform":
        return prepare_nonuniform_grid(args), False
    return prepare_uniform_grid(args), False
