# NS_Solver

NS_Solver solves two-dimensional incompressible flow on a staggered MAC grid. It uses finite volumes, SSP-RK3 momentum integration, a pressure projection and direct immersed-boundary forcing. Uniform and stretched grids, prescribed body motion, free structural response and equal-diameter tandem cylinders share one simulation driver.

For stationary and flapping airfoils, see [NACA0012 cases, verification and limitations](docs/NACA0012.md) and the [development log](docs/NACA0012_PROGRESS.md).

## Quick start

Use Python 3.10 or newer. In a fresh environment, install the serial requirements and run the short two-case study. Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash after creating it.

```bash
python -m venv .venv
```

```bash
python -m pip install -r requirements.txt
python -m studies.run studies/smoke.toml
python -m analysis.studies.power output/studies/smoke --t-min 0.1
python -m studies.run studies/smoke.toml --resume
```

NumPy and SciPy are the default flow and pressure backends. The optional HDF5 and legacy MPI helper packages are listed in `requirements-optional.txt`. Native OpenMP and PARDISO are selected separately.

## Single simulations

```bash
python main.py
python main.py --case tandem/spacing_03D --t_end 20
python main.py --config cases/examples/documentation_example.toml --nx 256
python main.py --config config.txt --experiment-config experimental_config.txt --post-config post_config.txt
python main.py --help
```

The default case is `configs/reference.toml`. Named cases and the reference run create timestamped directories under `output/runs/`. Use `--outdir` to choose a location and `--results-dir` to set a report destination. Custom paths in explicit configuration files remain usable. Each run retains resolved TOML, JSON invocation metadata, a log, prepared grid and restartable `snap_*.npz` files. Motion histories and analysis files depend on the chosen settings.

The following sequence prepares a grid, advances a case and extends it in place. It assumes an unused `output/runs/example` directory.

```bash
python -m tools.pre_generate_grid --config configs/reference.toml --outdir output/runs/example
python main.py --case reference --outdir output/runs/example --t_end 20
python main.py --case reference --outdir output/runs/example --resume-latest true --t_end 40
python -m tools.interpolate_restart output/runs/example/snap_040.0000.npz output/runs/example/restart/fine.npz --nx 512 --ny 1024 --write-grid
```

For a new grid use matching target metadata when restarting. See the [configuration and study guide](docs/CONFIGURATION.md) for overlays, precedence, body arrays, restart history, sweep syntax and conversion.

## Studies and archived campaigns

```bash
python -m studies.run studies/spacing.toml
python -m studies.run studies/spacing.toml --resume
python -m analysis.studies.power output/studies/spacing
python studies/tandem_cylinders/compare_results.py --study output/studies/spacing
```

This is the full eleven-case campaign. `studies/smoke.toml` is a small execution check. Study folders contain an atomic execution manifest and one directory per case and parameter combination. The runner skips completed jobs when resuming and checks input fingerprints.

The historical launchers and analysis tools preserve the older research layouts. The following commands use the original campaign inputs or saved local histories.

```bash
python studies/tandem_256x512/run_all.py --check
python studies/tandem_256x512/generate_power_graphs.py
python studies/tandem_cylinders/run.py --case spacing_03D --check
python studies/tandem_cylinders/compare_results.py --histories-only
python studies/furi/rerun_aero_t165.py
```

The coarse power graph script requires the original snapshots and monitors. The newer workspace can reproduce the outlet and normalized power tables from archived reports and velocity histories alone. See [coarse tandem](cases/tandem_spacing_256x512/README.md), [newer tandem](studies/tandem_cylinders/README.md) and [Furi restarts](studies/furi/README.md) for batch and PowerShell commands.

## Analysis and visualization

These commands use the example run above. The aerodynamic analysis extracts lift, drag, a lift-spectrum peak and Strouhal estimates. The post settings also support drag decomposition, pressure coefficients, displacement spectra, mean and RMS fields, and damper energy.

```bash
python -m analysis.single.aerodynamics --indir output/runs/example --config configs/reference.toml --use-cylinder-diameter --t-min 1 --save-series output/runs/example/reports/aero.csv --save-report output/runs/example/reports/aero_report.txt --include-harvested-power --harvested-power-t-min 10
python -m analysis.single.time_average --indir output/runs/example --t-min 10 --results-dir output/runs/example/reports --plot
python -m analysis.visualization.viewer --snapshot-dir output/runs/example --list
python -m analysis.visualization.viewer --snapshot-dir output/runs/example -k p --results-dir output/runs/example/reports --save pressure.png
python -m analysis.visualization.viewer --coeff-file output/runs/example/reports/aero.csv --plot-coeffs --results-dir output/runs/example/reports --save coeff_history.png
python -m analysis.visualization.viewer --snapshot-dir output/runs/example --plot-ibm --results-dir output/runs/example/reports --save ibm.png
python -m analysis.visualization.viewer --snapshot-dir output/runs/example --config configs/reference.toml --plot-vorticity-video --video-frame-stride 5 --results-dir output/runs/example/reports --save vorticity.gif
```

Mechanical power is `c * velocity_y**2` per damper. The analysis uses saved damping, every-step velocity histories when available, interpolated interval boundaries and time-weighted trapezoidal integration. The snapshot fallback depends on the save interval. Tandem surface coefficients describe the primary body. Integrated IBM loads include both bodies.

## Acceleration, scaling and pressure research

Use an OpenMP-capable C compiler for the native kernels. For PARDISO, make the threaded oneMKL runtime available or set `NS_MKL_LIBRARY` to its full path. Benchmark launchers require fresh output directories.

```bash
python -m tools.build_openmp
python main.py --case reference --backend openmp --threads 4
python main.py --case reference --backend openmp --threads 4 --pressure-backend pardiso --pressure-threads 8
python -m benchmarks.openmp --scaling both --threads 1 2 4 --grids 256x512 --weak-base 128x128 --outdir output/benchmarks/flow
python -m benchmarks.pressure --flow-threads 4 --threads 1 2 4 --grids 256x512 --outdir output/benchmarks/pressure
python experiments/pressure_multigrid.py --methods scipy geometric --flow-threads 0 --outdir output/experiments/multigrid
python experiments/validate_multigrid.py --method geometric --flow-threads 0 --out output/experiments/geometric.json
```

See [backend setup and measurement](docs/BACKENDS.md) and the [experimental multigrid harness](experiments/README.md) for PyAMG, AMGCL builds, the pilot and long wake validation.

## Slurm and ASU Sol

For the [stationary-cylinder parallelization study](docs/CYLINDER_SCALING.md), use the dedicated accuracy checks, fixed-RHS and full-step sweeps, and analysis commands in that guide.

Submit from the repository root after activating the appropriate environment. Set the shell variables `PARTITION` and `QOS` to account-specific values. Use `NS_COMPILER_MODULE` for an optional module load, `CC` for the compiler, `NS_PYTHON` for the interpreter, and `NS_RUN_ROOT` for the job directory. Set `NS_BUILD_OPENMP=0` with `NS_OPENMP_LIBRARY` to reuse a compatible build.

```bash
sbatch --partition="$PARTITION" --qos="$QOS" --cpus-per-task=8 --mem=16G --time=02:00:00 hpc/sol_openmp_sim.sbatch --case reference
sbatch --cpus-per-task=32 --mem=32G --time=04:00:00 hpc/sol_openmp_bench.sbatch
sbatch --cpus-per-task=32 --mem=32G --time=04:00:00 hpc/sol_openmp_bench.sbatch --pressure-benchmark
```

The scripts launch one task on one node. Simulation jobs default to `output/runs/sol-openmp-JOBID/` and benchmarks to `output/benchmarks/sol-openmp-JOBID/`. Slurm captures the submission log according to `--output`. Pressure benchmarking requires oneMKL. Local validation covers Bash syntax and mocked launches. Actual Sol execution is pending.

## Validation and reference

```bash
python -m pytest -q -rs
```

For all accelerated tests and both long wake comparisons, build OpenMP, provide oneMKL and set `NS_REQUIRE_OPENMP`, `NS_REQUIRE_PARDISO`, `NS_OPENMP_SHEDDING` and `NS_PARDISO_SHEDDING` to `1`. In PowerShell use `$env:NS_OPENMP_SHEDDING = '1'` for each variable. In Bash use `export NS_OPENMP_SHEDDING=1`.

- [Test and reproduction results](docs/VALIDATION.md)
- [Structure and architecture](docs/README.md)
- [Configuration fields](docs/FIELDS.md)
- [Migration from earlier paths and commands](docs/MIGRATION.md)
- [Refactoring history](REFACTOR_PROGRESS.md)
