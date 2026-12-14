# Simulation configuration

Run commands from the repository root. All paths below use forward slashes and work with Python on Windows and Linux.

```bash
python main.py
python main.py --case tandem/spacing_03D --t_end 20
python main.py --config cases/examples/documentation_example.toml --nx 256 --ny 512
python main.py --config config.txt --experiment-config experimental_config.txt --post-config post_config.txt
python -m tools.convert_config config.txt --experiment experimental_config.txt --post post_config.txt --out output/converted.toml
```

`--case reference` selects `configs/reference.toml`. Other IDs are forward-slash paths relative to `cases/` with the final `.toml` removed. Choose either `--case` or `--config`. The latter accepts external files and retains custom output destinations. The converter refuses to overwrite an existing file.

## Precedence

The driver starts with its fallback values, reads `configs/defaults.toml`, applies the selected case, then each `--study-config` file in order. Explicit CLI flags take priority. Each TOML file is validated. Tables merge by key and arrays replace the entire previous array. A body override must include every body and all body settings to retain. For a sweep that changes one field on an existing body, use the study runner.

Legacy TXT inputs use the original KEY = VALUE parser and optional experiment and post sidecars. Passing either sidecar alone selects the root TXT case. TOML collects all three scopes into one file. TOML overlays apply to TOML cases. `enable_experimental_config` still gates experimental fields, including structural and downstream settings.

For a short run, save this overlay as `short.toml` and use `python main.py --case reference --study-config short.toml --outdir output/runs/short`.

```toml
[grid]
nx = 96
ny = 96
uniform_grid = true

[time]
t_end = 0.5

[output]
save_dt = 0.05

[post]
plot = false
auto_generate_vorticity_video = false
auto_generate_coeff_history = false
auto_generate_aero_report = false
auto_generate_shedding_spectrum = false
auto_generate_drag_decomposition = false
auto_generate_drag_decomposition_plot = false
```

## Tables and units

| Table | Settings |
| --- | --- |
| `domain` | `lx`, `ly` and coordinate bounds in domain units. Bounds determine final lengths. |
| `grid` | `nx`, `ny`, `uniform_grid`, stretching factors `grid_beta_x` and `grid_beta_y` and core bounds `grid_uniform_x_start` through `grid_uniform_y_end`. Set both intervals on stretched grids. |
| `fluid` | `re` and `re_is_cylinder_based`. Cylinder-based viscosity uses inflow speed and nominal diameter. |
| `boundary`, `initial` | Face types, wall, farfield and outlet controls, inflow components, startup perturbation in percent. |
| `time`, `output` | `t_end` and `save_dt` in solver time units, dimensionless `cfl`, destinations, restart controls and verbosity. `save_dt` belongs in `[output]`. |
| `backend` | `backend = "numpy"` or `"openmp"`, `threads`, `openmp_stage = "full"` or `"momentum"`. |
| `pressure` | `pressure_backend = "scipy"` or `"pardiso"` and `pressure_threads`. Factors are reused within a solver instance. |
| `experiment` | `enable_experimental_config` and `truncate_y_cells` per end. |
| `post` | Plot switches, sampling, spectrum, statistics, power windows and restart interpolation. |
| `[[bodies]]` | `role = "primary"` or `"downstream"`. Use nested `[bodies.geometry]`, `[bodies.motion]` and `[bodies.structure]` as appropriate. |

See the [complete reference case](../configs/reference.toml), [field guide](FIELDS.md) and [accepted keys and types](../src/configuration/schema.py). The parser rejects unknown keys, misplaced fields, incorrect types and duplicate roles. Strings including `"off"` must be quoted. Zero or negative size sentinels and center-coordinate fallbacks retain their original meanings.

The primary body uses `cylinder`, its center, radius and experimental shape. The existing stationary, constant or oscillatory rotation, imposed X/Y/XY translation and free X/Y/angular dynamics retain their mode constraints. Translation amplitudes are percentages of diameter, frequencies are cycles per solver time unit, phases are degrees and angular velocities use radians per solver time unit. Prescribed translation and rotation are mutually exclusive. Free motion requires stationary prescribed modes. The downstream body is an equal-radius circle displaced by `cylinder_downstream_spacing_ratio` diameters. Free Y motion gives it an independent oscillator. The [L/D = 3 example](../cases/tandem/spacing_03D.toml) uses three diameters of spacing in a two-dimensional domain.

## Run records and restarts

Named and default runs use `output/runs/<label>/<UTC timestamp>/`. The driver prints the resolved configuration path at startup. Explicit destinations, including study overrides and legacy campaign paths, are supported. Set `--outdir` for a reproducible location and `--results-dir` to redirect automatic reports. The standard report folder is `reports/` inside the run. Historical `output/<case>/simulation` layouts still use sibling `results/<case>` for grids, monitors and reports.

```bash
python main.py --case reference --study-config short.toml --outdir output/runs/short --resume-latest true --t_end 1
python main.py --case reference --study-config short.toml --outdir output/runs/branch --resume-from output/runs/short/snap_001.0000.npz --t_end 2
```

Use matching grid and geometry settings. An explicit `--resume-from` selects a snapshot ahead of `--resume-latest`. Specify a later end time. In the same directory, monitor rows before the checkpoint are kept, then the checkpoint and new continuation are written. A new directory starts its monitor at the resume time. Snapshot saving uses atomic replacement. Each invocation adds a resolved TOML and matching JSON record and appends to `run.log`. The TOML records parsed arguments, unset values and effective thread counts. It is an audit record. Use the original case and overrides or a study's `input.toml` to replay the configuration.

## Parametric studies

```bash
python -m studies.run studies/smoke.toml
python -m studies.run studies/smoke.toml --resume
python -m analysis.studies.power output/studies/smoke --t-min 0.1
python -m studies.run studies/spacing.toml
python studies/tandem_cylinders/compare_results.py --study output/studies/spacing
```

The smoke study executes two short free-Y tandem simulations. The spacing study uses all eleven full-size inputs including the isolated and extended-outlet controls. Each spacing case has its own dense mesh region. Preserve these per-case settings for reproducing the historical campaign.

```toml
cases = ["tandem/spacing_03D", "tandem/spacing_05D"]

[override.backend]
backend = "openmp"
threads = 4

[sweep]
"fluid.re" = [90.0, 100.0]
"bodies.primary.structure.cylinder_free_y_damping" = [1.0, 2.0]
```

The above study produces eight runs. The runner applies `[override]` as a normal TOML overlay, then expands the Cartesian product of the quoted parameter names. Keys use `table.field` or `bodies.role.table.field`. Body sweeps modify one field of a selected body and preserve the others. The runner assigns output, report and interpolation paths to each run. It launches one subprocess at a time. Standalone analysis reads completed entries independently.

The default directory is `output/studies/<study stem>`. Use `--outdir` to choose another. Each run ID includes the case label and a digest of the case ID and merged configuration. The atomic `manifest.json` stores the full hashes, parameters, status, commands, attempt timestamps and exit codes. Each subfolder retains `input.toml`, `execution.log` and the normal run records. A file lock prevents concurrent launchers for the same directory. Duplicate combinations are rejected.

`--resume` skips completed entries and resumes unfinished ones from their latest readable checkpoint, or starts them from their input if no checkpoint exists. The runner stops at the first failed child and retains earlier results. Inspect its `execution.log`, correct the runtime problem and repeat with `--resume`. Changed case contents, defaults or sweep order require a new study directory.
