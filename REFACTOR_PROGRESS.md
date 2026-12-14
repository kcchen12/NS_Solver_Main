# CFD repository refactor progress

Phase 1 starts from `792944d` on `refactor/case-organization`. The solver,
geometry, flow and pressure backends, analysis code, and study runners retain
their existing layout.

## Restored changes

- The stash restored report-directory routing, restart-history handling, power
  averaging and plotting changes, associated tests, and ignore rules. The TOML
  changes in `main.py` were reconciled separately so those restored edits stay
  available in the working tree.
- The old tracked `cases/tandem_spacing_256x512/` tree has pending deletions,
  including its runner and historical power CSV and PNG. The local ignored
  `results/tandem_cylinders/` workspace is a newer suite with different run
  directories, spacing coverage, analysis outputs, and scripts. The older
  tracked files remain available in `792944d`; the phase commit does not
  stage their deletions or move any historical outputs.
- The stash backup and the untracked stash-command text file remain local.

## TOML configuration

```bash
python main.py
python main.py --config configs/migrated/tandem/spacing_03D.toml --backend openmp --threads 8
python main.py --config configs/reference.toml --study-config my_overrides.toml --t_end 20
python convert_config.py config.txt --experiment experimental_config.txt --post post_config.txt --out my_case.toml
```

The default entry point reads `configs/reference.toml`. The order is the
existing driver fallbacks, `configs/defaults.toml`, the case TOML, any
`--study-config` files in command-line order, then explicit CLI flags.
Tables merge by key. Arrays, including `[[bodies]]`, replace the whole
array. To change a body in a study TOML, supply every body that the run
should use. Body roles map to the existing primary and downstream
cylinders. The downstream body supports the existing equal-diameter
tandem model and its spacing and monitoring settings. Its shape and free
motion remain governed by the solver's existing tandem rules.

Tables retain existing parameter names so field meanings, units, and
sentinels remain traceable to the original input files. Lengths use the
solver's domain units, times use its time units, rotation phases use
degrees, and spacing and amplitudes expressed as ratios or percentages are
dimensionless. `enable_experimental_config` retains the historical
experimental-settings gate. Unknown TOML keys, incorrect types, and invalid
basic ranges report errors. The existing driver still checks mode and
geometry compatibility.

The legacy TXT path still works with `--config`, `--experiment-config`,
and `--post-config`. The grid and post-processing utilities can read an
explicit TOML path through the compatibility reader. A normal CLI simulation
writes a resolved configuration in its output directory with effective
thread counts. Restarting into that directory adds a new configuration file
and preserves earlier records.

`configs/migration_manifest.json` maps all 21 configurations to their TXT
sources and records checksums of the resolved legacy solver arguments. It
covers the active defaults, documentation example, four Furi runs, newer
tandem workspace, and the four archived spacing cases. The migration compared
the actual parsed solver arguments before and after conversion.

## Verification

The targeted baseline passed 58 tests. After migration, 88 targeted tests
passed, covering the 21 resolved configurations, precedence, body replacement,
validation errors, restart configuration records, and the existing downstream,
translation, spacing-runner, and follow-up analysis behavior.
The isolated commit candidate passed all 30 TOML tests, then advanced a short
simulation from `t=0` to `0.02` and restarted to `0.04`. Both the simulation
and restart left separate resolved configuration records.

## Remaining phases

- Finish case and study organization, including a reproducible study runner
  and manifest. Reconcile and track useful restored runner and analysis work
  separately from generated data and the old-suite deletions.
- Generalize geometry and motion before reorganizing solver and backend
  modules. Keep experimental multigrid outside the simulation CLI.
- Reorganize post-processing, output layouts, benchmarks, and HPC tooling.
  Validate historical cases and Sol execution when those phases reach them.

## Phase 2 complete

The reference and 20 named cases retain all 21 original argument hashes.
Use `python main.py --case tandem/spacing_03D` or an explicit TOML or TXT
path. Run `python -m studies.run studies/smoke.toml` and repeat with
`--resume`. Studies expand Cartesian sweeps, including individual body fields,
and record input fingerprints, commands, attempts, logs and resolved settings.
The 256x512 suite's tracked TXT files, figure and power table were restored.
Its scripts moved to studies/tandem_256x512. The newer campaign and Furi
scripts now have tracked copies under studies, with their historical data in
place. Included restored split-report, power and history changes and tests.
The backup stash and unrelated local text file remain.

97 targeted tests passed. Extending the resume test exposed a one-step
fixture with no earlier checkpoint. After lengthening that smoke example to
t=0.25, all 3 study tests passed including checkpoint resumption and locking.

## Phase 3 complete

Shape and Pose describe geometry on the two face grids. FaceMasks dispatches
existing kernels, retaining OpenMP overrides. Prescribed motion, structural
response and driver body setup live under src/geometry. The existing generic
symmetric profile, polygon and other shapes retain their formulas. The nominal
diameter remains the reference length. Force and moment integration, ordering
and restart state stay with IBM.

IBM, translation, tandem, solver and OpenMP checks passed 113 tests with
one opt-in long wake test deferred to Phase 6.

## Phase 4 complete

The numerical modules and runtime grid, time loop and checkpoint handling are
under src/solver. src/configuration contains parsing, schema and CLI validation.
src/backends selects NumPy or OpenMP independently of the cached SciPy or
PARDISO pressure solve. Compatibility imports and native library paths preserve
existing callers. Optional HDF5 and MPI helper dependencies are separately
installable. The benchmark and multigrid harness patch the projection module.

Built the OpenMP DLL with local GCC. With the fresh DLL and installed oneMKL,
152 targeted tests passed and the two long wake tests were deferred. An isolated
24x16 simulation reached t=0.01 with MPI, HDF5, OpenMP and PARDISO imports
disabled.

## Phase 5 complete

Moved single-run analysis, plotting, benchmark workers, launch scripts and
development tools into their workflow directories. Legacy Python entry points
delegate to the new modules. Promoted the ignored iterative-pressure pilot
into experiments. CLI runs retain resolved TOML, logs, JSON metadata, grids,
snapshots and relevant motion histories. Named cases use timestamped run
folders. Both historical split output and manifest-driven power analysis work.

136 tests passed with one missing import in coefficient plotting. Replaced
that call with pathlib and passed 63 focused checks including the failing case,
study power, resumption, and three mocked Slurm launches. Ran strong and weak
scaling at 1 and 2 threads and SciPy/PARDISO benchmarks on small grids. A named
tandem CLI case reached t=0.05 using 2 flow threads and 1 pressure thread.
All HPC testing was local.
