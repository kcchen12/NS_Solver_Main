# Migration from the original layout and Phase 1

Run the commands from the repository root. The root Python tools still delegate to their replacements. Use the module commands for new scripts. The [migration manifest](../configs/migration_manifest.json) records all 21 TXT source triples and resolved argument hashes.

| Previous path or command | Current path or command |
| --- | --- |
| `python main.py` | Same entry point with `configs/reference.toml` |
| `configs/migrated/documentation_example.toml` | `--case examples/documentation_example` |
| `configs/migrated/furi/*.toml` | `cases/furi/*.toml` |
| `configs/migrated/tandem/*.toml` | `cases/tandem/*.toml`, for example `--case tandem/spacing_03D` |
| `configs/migrated/tandem_256x512/*.toml` | `cases/tandem_spacing_256x512/*.toml`, for example `--case tandem_spacing_256x512/spacing_3D` |
| `config.txt`, `experimental_config.txt`, `post_config.txt` | Supported with the three legacy flags. Convert with `python -m tools.convert_config`. |
| `cases/tandem_spacing_256x512/run_all.py` and `run_all.ps1` | `studies/tandem_256x512/` with the same filenames |
| `cases/tandem_spacing_256x512/generate_power_graphs.py` | `studies/tandem_256x512/generate_power_graphs.py` |
| `results/tandem_cylinders/*.py` and `*.ps1` | `studies/tandem_cylinders/` for the local campaign. Use `studies/spacing.toml` for isolated new runs. |
| `results/cases_for_furi/` scripts | `studies/furi/` |
| `analyze_aerodynamics.py`, `time_average_snapshots.py` | `python -m analysis.single.aerodynamics`, `python -m analysis.single.time_average` |
| `view_snapshot_viewer.py` | `python -m analysis.visualization.viewer` |
| `src/harvested_power.py` | `analysis/single/harvested_power.py` and `python -m analysis.studies.power` |
| `benchmark_openmp.py`, `benchmark_pressure.py` | `python -m benchmarks.openmp`, `python -m benchmarks.pressure` |
| `build_openmp.py`, `pre_generate_grid.py`, `interpolate_restart.py`, `convert_config.py` | `python -m tools.<original stem>` |
| `scripts/sol_openmp_*` | `hpc/sol_openmp_*` |
| `output/pressure-local/iterative_pilot.py` | `python experiments/iterative_pilot.py` with PyAMG installed |
| `src/config.py`, `config_schema.py`, `configuration.py` | `src/configuration/legacy.py`, `schema.py` and package API |
| `src/solver.py` | `src/solver/projection.py`. `from src.solver import FractionalStepSolver` still works. |
| `src/{grid,boundary,operators,poisson,rk3,ibm,parallel}.py` | Same filenames in `src/solver/` with compatibility imports |
| `src/openmp_solver.py`, `openmp_kernels.c`, `pardiso.py`, `threading_config.py` | `src/backends/`, with `openmp_solver.py` renamed to `openmp.py`. Built libraries still default to `src/_openmp_native.dll` or `.so`. |

## Historical data

The original 256×512 campaign has four spacings, saved power means over t=0–100 and a tracked overview figure. The archived TXT inputs and power artifacts stay under `cases/tandem_spacing_256x512/`. Regenerated summaries go to `output/studies/tandem_256x512/power_graphs/`. The newer workspace uses nine spacings, a measured isolated-cylinder baseline and a 20-diameter extended-outlet control. Its saved means use t=140–200. Both campaigns keep their existing results and restart paths.

The local workspace can be analyzed from saved reports and histories even when the raw snapshots are offline. Use `python studies/tandem_cylinders/compare_results.py --histories-only`. This reads recorded damping, validates the grid and monitor columns, and writes a separate comparison to `output/studies/tandem-archive/comparisons/`. With snapshots available, omit that flag to validate the original run metadata. Use `--outdir` to choose a separate destination. The original workspace scripts expect the local archive. The named cases and TOML study runner work from a checkout with the tracked inputs.

For old flat `output/snap_*.npz` runs, pass `--outdir output --results-dir results` when continuing or `--indir output` for analysis. For newly named cases, use the path printed at startup. The split historical layout is recognized by the grid, restart, viewer and power readers. Match the old body, grid and restart time before extending a simulation.

See [configuration and studies](CONFIGURATION.md) and the [command guide](../README.md).
