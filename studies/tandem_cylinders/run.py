"""Run selected cylinder cases concurrently and refresh the study plots."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys


SOURCE = Path(__file__).resolve().parent
SUITE = SOURCE.parents[1] / "results/tandem_cylinders"
REPO = SUITE.parents[1]
ORIGINAL_CASES = {f"spacing_{spacing:02d}D" for spacing in (2, 3, 5, 7)}
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(SOURCE))
from case_paths import case_output_dir, case_results_dir, spacing_cases


def clear_run_outputs(work):
    """Remove generated data for one case, preserving its logs."""
    expected = case_output_dir(SUITE.resolve(), work.name)
    if work.is_symlink() or work.resolve() != expected:
        raise ValueError(f"Unexpected run directory: {work}")
    targets = (work / "simulation", case_results_dir(SUITE, work.name))
    allowed = (expected / "simulation", case_results_dir(SUITE.resolve(), work.name))
    for target, expected_path in zip(targets, allowed):
        if target.is_symlink() or target.resolve() != expected_path:
            raise ValueError(f"Refusing to remove redirected output directory: {target}")
    for target in targets:
        if target.exists():
            shutil.rmtree(target)


def check_spacing(case, args):
    spacing = args.cylinder_downstream_spacing_ratio
    assert (args.nx, args.ny) == (384, 512)
    assert (args.x_min, args.x_max) == (-10.0, 50.0)
    rear_center = args.cylinder_center_x + spacing * 2 * args.cylinder_radius
    assert args.uniform_x_start == -2.0
    assert abs(args.uniform_x_end - (rear_center + 20.0)) < 1e-9
    assert args.uniform_x_end < args.x_max
    print(f"{case}: {args.nx}x{args.ny}, L/D={spacing:g}, "
          f"x=[{args.x_min:g}, {args.x_max:g}], "
          f"dense x=[{args.uniform_x_start:g}, {args.uniform_x_end:g}]")


def check_outlet_case(case, args, driver):
    import numpy as np
    from src.solver.grid import CartesianGrid, build_nonuniform_grid_metadata, stretched_faces_center_uniform

    grid = CartesianGrid.from_metadata(build_nonuniform_grid_metadata(
        nx=args.nx, ny=args.ny, lx=args.lx, ly=args.ly,
        beta_x=args.beta_x, beta_y=args.beta_y,
        x_min=args.x_min, y_min=args.y_min,
        uniform_x_start=args.uniform_x_start, uniform_x_end=args.uniform_x_end,
        uniform_y_start=args.uniform_y_start, uniform_y_end=args.uniform_y_end,
    ))
    assert args.ny == 512 and (args.y_min, args.y_max) == (-20, 20)
    assert (args.uniform_y_start, args.uniform_y_end) == (-4, 4)
    assert (args.uniform_x_start, args.uniform_x_end) == (-2, 40)
    assert args.cylinder_free_y_dof
    assert np.isinf(args.cylinder_free_y_max_displacement_percent)
    if case == "tandem_spacing_20D_outlet_100":
        assert args.cylinder_downstream and args.cylinder_downstream_spacing_ratio == 20
        assert (args.nx, args.x_min, args.x_max) == (618, -10, 100)
        assert args.cylinder_downstream_monitor_velocity_squared
        reference, _, _ = stretched_faces_center_uniform(384, 60, 2, (8, 50))
        core = grid.dx_cells[(grid.xc > -2) & (grid.xc < 40)]
        reference_core = np.diff(reference)[(reference[:-1] >= 8) & (reference[1:] <= 50)]
        np.testing.assert_allclose(core, reference_core.mean(), rtol=1e-10)
    else:
        assert not args.cylinder_downstream
        assert (args.nx, args.x_min, args.x_max) == (384, -10, 50)
        assert args.cylinder_free_y_monitor_velocity_squared
    assert np.all(np.diff(grid.xf) > 0)
    print(f"{case}: {args.nx}x{args.ny}, X=[{args.x_min:g},{args.x_max:g}], "
          f"core=[-2,40], near-cylinder dx={grid.dx_min:.6g}", flush=True)
    driver._plot_grid(grid, args)


def run_case(case, check_only, overwrite):
    os.environ["MPLBACKEND"] = "Agg"
    import main
    from restart import prepare_restart

    # Each child process owns its cwd and main.RESULTS_DIR.
    work = case_output_dir(SUITE, case.name)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    main.RESULTS_DIR = str(case_results_dir(SUITE, case.name))
    sys.argv = [str(REPO / "main.py"),
                "--config", str(case / "config.txt"),
                "--experiment-config", str(case / "experimental_config.txt"),
                "--post-config", str(SUITE / "configs" / "post_config.txt"),
                "--outdir", str(work / "simulation")]
    args = main.parse_args()
    args.results_dir = main.RESULTS_DIR
    if check_only:
        if case.name.startswith("spacing_"):
            check_spacing(case.name, args)
        else:
            check_outlet_case(case.name, args, main)
        return
    if overwrite:
        clear_run_outputs(work)
    elif not any(Path(args.outdir).glob("snap_*.npz")) and any(
        Path(args.results_dir).glob("*velocity_squared.csv")
    ):
        raise RuntimeError("Archived histories exist without restart snapshots. "
                           "Use studies/spacing.toml for a fresh run in a separate folder.")
    if prepare_restart(main, args):
        main.execute(args)


def launch(case, check_only, overwrite):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--case", case.name]
    if check_only:
        command.append("--check")
    if overwrite:
        command.append("--overwrite")
    work = case_output_dir(SUITE, case.name)
    work.mkdir(parents=True, exist_ok=True)
    log = work / ("check.log" if check_only else "run.log")
    with log.open("w" if check_only else "a", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    return case.name, result.returncode, log


def cli():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=5, help="Concurrent cases (default: 5)")
    parser.add_argument("--check", action="store_true", help="Validate without simulating")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", help="Run one named config directory")
    selection.add_argument("--all-cases", action="store_true", help="Run all cases (default)")
    selection.add_argument("--spacing-only", action="store_true", help="Run the nine spacing cases")
    selection.add_argument("--original-cases", action="store_true", help="Run only spacings 2D, 3D, 5D, and 7D")
    parser.add_argument("--overwrite", action="store_true",
                        help="Restart selected cases from t=0 (ignored with --check)")
    options = parser.parse_args()
    if options.jobs < 1:
        parser.error("--jobs must be positive")
    cases = sorted(path.parent for path in (SUITE / "configs").glob("*/config.txt"))
    if options.case:
        match = re.fullmatch(r"(?:spacing_)?([0-9]+)D?", options.case)
        name = f"spacing_{int(match[1]):02d}D" if match else options.case
        case = next((case for case in cases if case.name == name), None)
        if case is None:
            parser.error(f"Unknown case: {options.case}")
        run_case(case, options.check, options.overwrite)
        return 0
    if options.spacing_only or options.original_cases:
        cases = spacing_cases(SUITE)
    if options.original_cases:
        cases = [case for case in cases if case.name in ORIGINAL_CASES]
    if not cases:
        parser.error("No case configs found")

    failed = False
    with ThreadPoolExecutor(max_workers=options.jobs) as pool:
        futures = [pool.submit(launch, case, options.check, options.overwrite) for case in cases]
        for future in as_completed(futures):
            name, status, log = future.result()
            failed |= status != 0
            print(f"{name}: {'OK' if status == 0 else 'FAILED'} | {log}", flush=True)
    if not failed and not options.check:
        scripts = ["plot_power.py"]
        if not (options.spacing_only or options.original_cases):
            scripts.append("compare_results.py")
        for script in scripts:
            if subprocess.run([sys.executable, str(SOURCE / script)]).returncode != 0:
                return 1
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(cli())
