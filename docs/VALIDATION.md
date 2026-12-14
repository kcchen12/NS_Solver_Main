# Refactor validation

Local Windows validation used Python 3.14, NumPy 2.4.4, SciPy 1.17.1, GCC and G++ from the existing w64devkit, the installed oneMKL runtime, PyAMG 5.4.1 and AMGCL 1.5.0 headers. The baseline for numerical comparisons was `d39dfa8` on `refactor/case-organization`.

## Regression suite

The final repository suite passed **269 tests in 204.92 seconds, with 0 failures and 0 skips**. Both optional runtimes were required and both long wake tests were enabled. The local JUnit record is `output/refactor-validation/pytest.xml`. The [backend guide](BACKENDS.md) covers library selection and compiler flags.

```powershell
$env:NS_REQUIRE_OPENMP = '1'
$env:NS_REQUIRE_PARDISO = '1'
$env:NS_OPENMP_SHEDDING = '1'
$env:NS_PARDISO_SHEDDING = '1'
$env:MPLBACKEND = 'Agg'
python -m pytest -q -rs --tb=short --durations=8 --junitxml=output/refactor-validation/pytest.xml
```

| Check | Observed result |
| --- | --- |
| Configuration | Parsed all 21 local TXT triples, compared each with the migrated TOML and verified each stored SHA-256 hash. All matched. |
| Phase 1 comparison | Short NumPy runs to t=0.16 at 96×96 on uniform and stretched grids produced 32 snapshots. All saved arrays and metadata matched the baseline exactly for circle, top indent, polygon, square, existing symmetric profile, translating, rotating, free Y and tandem setups. |
| Flow and pressure | NumPy, one-thread and multithreaded OpenMP, SciPy and PARDISO checks passed for fields, lift, drag, surface forcing, displacement, angles, moments, residuals, divergence and boundary flux. The suite checks single-factor reuse and overlapping body priority. |
| Long wake | Both 128×128 lift-spectrum comparisons passed using t=45–80 and a half-frequency-bin agreement criterion. The independent SciPy and AMGCL wake runs both gave St=0.1713803778 in 3,462 steps with bin width 0.0285634. |
| Restart and study | Both monitor layouts, checkpoint state, stale continuation trimming, configuration retention, two-run execution, completed-job skipping, interruption before the last checkpoint, input mismatch rejection and locking passed. |
| Historical results | Recomputed all nine normalized spacing rows and six outlet comparison rows from saved histories, damping reports and grid metadata. Both CSV tables matched the archived values exactly, including averaging intervals. Reprocessed all three Furi coefficient histories from t=165 using four Hann segments. |
| Builds and serial execution | Built the OpenMP C and AMGCL C++ DLLs. A serial 24×16 simulation reached t=0.01 with MPI, HDF5, OpenMP and PARDISO imports disabled. The named tandem CLI ran with two flow threads and one pressure thread. |
| Tooling | Exercised TOML conversion, prepared grids, fine restart interpolation, automatic and independent aerodynamic reports, field and coefficient plots, vorticity GIF, time averages, power analysis, and one input check in each legacy tandem launcher. |
| Slurm | All campaign PowerShell scripts parsed successfully. Bash syntax and three mocked launch paths passed for simulation, flow scaling and pressure scaling. The mocks check compiler module selection, binding, thread limits and forwarded flags. |

## Benchmark and experiment checks

The timings here served as workflow checks. The small sample sizes support numerical comparisons only. Use new output directories for repeats.

```bash
python -m benchmarks.openmp --grids 64x64 --weak-base 64x64 --threads 1 2 --scaling both --stages full --cases stationary --steps 2 --warmup 1 --repeats 1 --outdir output/benchmarks/phase5-flow
python -m benchmarks.pressure --grids 64x64 --threads 1 2 --flow-threads 2 --cases stationary --steps 2 --warmup 1 --repeats 1 --outdir output/benchmarks/phase5-pressure
```

The eight scaling rows reported zero maximum absolute differences in u, v, p, divergence, time, drag, lift and net flux. The three pressure rows had maximum absolute differences of 4.44e-16 in u, 2.32e-16 in v, 4.22e-15 in p, 7.98e-16 in divergence and 1.21e-16 in net flux. These are differences between backends.

The research harness ran ten samples on 64×64 with SciPy, PARDISO, PyAMG, geometric multigrid and AMGCL, including cold and warm starts for the iterative solvers. Each iterative method passed six matrix checks, four coupled trajectories and the convergence check. Maximum trajectory residuals were 5.84e-13 for PyAMG, 3.14e-13 for geometric multigrid and 3.57e-13 for AMGCL. The additional AMGCL wake run reached a maximum residual of 4.09e-13. See [multigrid reproduction](../experiments/README.md).

The earlier active-block pilot ran on 128×256 and 256×512. All six AMG samples converged. **All six Jacobi-preconditioned CG samples reached the 700-iteration limit**. The archived pilot records the same six nonconvergences. The pilot remains experimental.

## Issues found and scope

- An early restart fixture produced just one checkpoint. Lengthening the test run produced multiple checkpoints and enabled an actual restart.
- The first plotting run found a missing import after extraction. The corrected history plot passed the focused tests and full suite.
- Initial unscoped pytest discovery produced 56 collection errors from archived checkout copies and third-party tests inside `output/`. `pyproject.toml` now selects the repository's `tests/` directory by default.
- The historical local tandem workspace contains reports, grids and histories with no raw snapshots. The explicit history-only path reproduced the saved tables. Snapshot-based analysis and restart were checked using generated runs and fixtures.
- Local testing covered Windows and Git Bash. Linux and ASU Sol execution remain unverified. Full-size production campaigns, cluster-scale performance and physical grid convergence are outside these validation results.

## Readiness

The numerical results support local merge review and the start of a dedicated airfoil design branch. Target-cluster validation remains open. Before treating airfoil loads as validated, establish geometry-specific reference quantities, surface integration, motion and restart tests. The original symmetric profile support remains as it was in Phase 1.
