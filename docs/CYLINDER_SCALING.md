# Stationary cylinder on ASU SOL

See the [512² pilot follow-up](CYLINDER_PILOT.md) for the divergence replay, pinned AMGCL build and three-repetition launch commands.

Run from the repository root. Local output is for functional checks only. The supplied SOL pilot contains one repetition. Full scaling measurements are pending.

## Frozen case

[stationary.json](../benchmarks/stationary.json) records the original commit and two pre-existing untracked paths. The factory is the noncompact stationary case from [the OpenMP regression](../tests/test_openmp.py), validated there at 128². The 512² target is a resolution change. This study checks implementation agreement, not physical grid convergence.

One fixed circle at (0,0), D=1, U=1, ν=0.01, Re=100. The domain is [−10,30] × [−20,20], uniform core [−2,12] × [−4,4], stretch β=2 on both axes. Unit inflow, convective outlet speed 1, Neumann farfields, zero outlet pressure. Start at t=0 with u=1, p=0 and v=0 plus 0.02 in the interior, then apply velocity BCs and IBM. Each grid saves these NumPy fields and face coordinates to initial.npz. All runs restore them. Adaptive dt uses suggest_dt with CFL 0.25, diffusion bound and cap 0.1. Validation replays the actual NumPy/SciPy dt sequence for five complete steps, including a separate row per field for step 1.

## Local checks

Use an activated project environment with SciPy >=1.14 for CG. On Windows replace python with .\.venv\Scripts\python.exe if needed. Reuse a compatible native build or run the first command with an OpenMP compiler on PATH.

```bash
python -m tools.build_openmp
python -m pytest -q tests/test_cylinder_study.py tests/test_hpc.py tests/test_openmp.py tests/test_grid.py tests/test_solver.py tests/test_rk3.py tests/test_pardiso.py
python -m benchmarks.cylinder smoke --checks-only --out output/cylinder-exact
python -m benchmarks.cylinder smoke --accept numerical --out output/cylinder-smoke
python -m benchmarks.cylinder_report output/cylinder-smoke
```

Smoke defaults to 64², one warm-up and two measured calls, one repetition, up to two threads. Each output path must be new unless resuming. Missing native dependencies are flagged. See [backend configuration](BACKENDS.md) and [multigrid builds](../experiments/README.md).

## SOL launch

Use a project virtual environment and an available GCC module or system compiler. Run environment setup and verification on a small compute allocation. Use your allocation's partition and QoS if needed via SBATCH_PARTITION and SBATCH_QOS. The commands assume python3 with venv and GCC/G++ are available. Use an existing environment instead if compute-node package downloads are restricted.

```bash
srun -N1 -n1 -c2 --mem=8G -t 00:20:00 --pty bash
python3 -m venv output/venv-sol
source output/venv-sol/bin/activate
python -m pip install -r requirements.txt 'scipy>=1.14' pyamg
gcc --version
g++ --version
python -m tools.build_openmp
python -c 'import numpy, scipy, pyamg; from src.backends.openmp import OpenMPKernels; print(OpenMPKernels(2).team_size)'
exit
```

Keep the environment outside Git tracking (for example put it in output/ or use .venv). Use a clean checkout for production. From the submission shell with the same compiler environment:

```bash
export NS_PYTHON="$PWD/output/venv-sol/bin/python"
export NS_CYL_ROOT="/scratch/$USER/ns-cylinder"
sinfo -N -o '%N %c %m %f'
bash hpc/cylinder.sh smoke
squeue -u "$USER"
```

For parallel pressure, export **AMGCL_HEADERS** to the directory containing amgcl/ from AMGCL 1.5.0 before submission, or **NS_AMGCL_LIBRARY** to a compatible prebuilt .so. For PARDISO load threaded oneMKL or export **NS_MKL_LIBRARY** to libmkl_rt.so.2 with its companion libraries available. Both are optional. The launcher builds flow kernels and, when headers are supplied, AMGCL per allocation. NS_COMPILER_MODULE, CC, CXX and NS_BUILD_OPENMP=0 with NS_OPENMP_LIBRARY are supported. Inspect smoke reports/status.csv and reports/accuracy.csv before proceeding.

The default gate requires exact array equality. The following comparative runs explicitly authorize the separate numerical criterion described below. Omit `--accept numerical` for a strict study. Keep all other flags identical between repetitions.

```bash
bash hpc/cylinder.sh pilot --threads 1 8 --warmup 100 --steps 100 --repeats 1 --accept numerical
squeue -u "$USER"
sacct -u "$USER" --format=JobID,State,Elapsed,AllocCPUS,MaxRSS,NodeList
ls -t "$NS_CYL_ROOT/logs"
```

Check peak_mib, setup_s, early_s, total_s and late_over_early in pilot reports/summary.csv. Compare the early warm-up average with the later measured average. Inspect reports/steps.csv for drift, dt, iterations and residuals. Extend warm-up if necessary. Computational warm-up establishes no physical steady state. Before committing to base 64, pilot its largest grid and chosen methods. Adjust resource requests from the pilot and live account limits. The examples assume AMGCL is available and accurate.

```bash
bash hpc/cylinder.sh pilot --grid 724 --threads 1 8 --methods amgcl --steps 10 --warmup 10 --repeats 1 --accept numerical
bash hpc/cylinder.sh strong --accept numerical
bash hpc/cylinder.sh weak --base 64 --methods amgcl --accept numerical
```

Use `--methods pardiso` if it wins the pilot. SciPy is always included. Omit unavailable candidates with `--methods geometric amg amgcl` for example. With no parallel pressure backend only flow scaling is meaningful. Select a smaller allocation with e.g. `CPUS=32 MEM=32G WALL=04:00:00 bash hpc/cylinder.sh strong --accept numerical`. Counts are filtered by allocation and affinity. Unsupported explicit counts are rejected.

The [ASU hardware table](https://docs.rc.asu.edu/supercomputer-hardware/) lists 128 cores on standard compute nodes. [ASU resource guidance](https://docs.rc.asu.edu/requesting-resources/) covers zen3, cpus-per-task and mem=0 for all allocatable memory. Small job requests use repository smoke and benchmark sizes. These are requests, not limits. Override CPU_FEATURE if needed. The launcher follows sol_openmp_env.sh with one node, one task, no SMT, srun core binding, spread placement, passive waiting, one active OpenMP level, and single-thread BLAS. Flow and pressure calls are sequential. PARDISO temporarily changes its local MKL budget and AMGCL scopes its OpenMP team. Each repetition runs in a fresh process, sequentially within one allocation including serial baselines. Pressure thread counts are budgets, not measured utilization. Check CPU model, affinity, hostname and job IDs in spec.json. Avoid pooling across models. Job/array IDs separate logs, build paths and result directories.

## Analysis and recovery

Resume checks job markers and raw result files independently of the reports. It recreates missing CSVs and refreshes plots when PNGs already exist under `reports/`. Run the analysis command to regenerate all plots if that folder is missing. For an older study, the standalone analysis command writes the new layout without moving legacy files. Keep running experiments on their original checkout because resume still verifies the source and commit.

Set RUN to the directory printed in the job log. For example, after the strong job finishes:

```bash
RUN=$(ls -dt "$NS_CYL_ROOT"/strong-* | head -1)
srun -N1 -n1 -c1 --mem=8G -t 00:15:00 "$NS_PYTHON" -m benchmarks.cylinder_report "$RUN"
ls "$RUN/reports"/*.csv "$RUN/reports"/*.png
```

Repeat for weak and pilot. The runner writes all six CSVs and report_seconds.txt to `$RUN/reports/`. The analysis command adds PNG plots there. Always pass the study root `$RUN` to both commands. The root retains manifest.json, job markers and the original per-test folders containing raw fields, spec.json, result.json and logs. Rebuilding the report from an interrupted run flags missing jobs. To continue use the same command and append `--resume --out "$RUN"`. A .running directory prevents concurrent writers. After a hard kill confirm the old job has ended before removing the empty lock with `rmdir "$RUN/.running"`. Resume compares manifest, source and native hashes, Git state, package versions, CPU model and allocation. Completed samples are skipped. Failed attempts retain unique directories. Use a new root after configuration changes.

- manifest.json freezes the case, code, environment versions, acceptance policy and expected jobs. Each worker stores spec, result and log. status.csv includes missing, blocked, unavailable, unconverged, failed and accuracy_failed jobs. Check it even when Slurm reports completion. A checks-only invocation intentionally leaves timing jobs missing.
- accuracy.csv lists exact equality per array, max absolute difference, relative L2 (zero for two zero arrays, inf for nonzero error against zero), and residuals. Compare u, v, p in the outlet gauge, divergence and both IBM forces. The fixed_rhs row uses the saved first predictor RHS and raw pressure before BC writes. The threads rows compare to the same method at one thread. The algorithm rows compare to serial SciPy. The optional numerical gate uses elementwise |Δ| ≤ 2e−10 + 2e−9 |reference| from the flow regression, including force, divergence and raw pressure. Both gates require original-system infinity residual divided by max(1, ‖b‖∞) ≤ 5e−10. No rounding precedes any comparison.
- steps.csv records pressure-only solves or complete steps, by default 101–200. The fixed RHS uses zero initial guesses for every CG call. Coupled runs also start CG from zero. Setup, serialization, diagnostics, pressure snapshot copy and plotting are outside step timing. Timers include CFL selection and wrapper overhead. ComponentTimes subtracts nested calls. Native convection/diffusion and RK arithmetic share a kernel. IBM includes force evaluation. other_s captures remaining work. repetitions.csv gives setup components, memory, result output and arithmetic means. report_seconds.txt covers CSV generation.
- summary.csv uses medians across three repetition means and median absolute deviation (MAD) of those means. nonpressure_rank lists the most expensive named routines excluding pressure, largest first. Its first two entries identify the next two costs if pressure dominates. Only complete groups enter plots. Missing baselines leave ratios blank. The pressure plot compares solvers on identical systems. Fixed uses one flow thread. Coupled scales flow and parallel pressure together, keeping serial pressure at one. Strong speedup is own one-thread time / time at t, efficiency divides by t. vs_serial uses NumPy/SciPy at the same grid, or SciPy pressure alone for pressure-only runs.
- grids.csv records actual load. At 512² and 128 threads there are 2,048 cells/thread. The 2,000 guideline guarantees no speedup. Weak efficiency is own base time / scaled step time. Compare pressure time and iterations too. Resolution affects conditioning and adaptive dt, so total time to a physical endpoint is a different metric.

| Threads | Provisional square side | Cells/thread |
|---:|---:|---:|
|1|64|4096|
|2|90|4050|
|4|128|4096|
|8|182|4140.5|
|16|256|4096|
|32|362|4095.125|
|64|512|4096|
|128|724|4095.125|

The nearest even side preserves mirrored y spacing. The base uses the validated small benchmark grid and requires pilot confirmation.

## Pressure methods and local findings

The stretched CSR matrix is nonsymmetric. Outlet identity rows ground the solution without an extra pin. The worker checks this mask, matrix identity across workers and weighted symmetry and positive diagonals for CG. The [energy argument and matrix tests](../experiments/README.md) justify the SPD active system −diag(area) A[F,F] and matching weighted RHS. Reinsert zeros before checking the full system. Matrices and factors or hierarchies are reused within each repetition.

1. Cached direct LU uses serial SciPy or threaded oneMKL PARDISO.
2. Algebraic multigrid CG uses serial PyAMG smoothed aggregation or native threaded AMGCL with matched Jacobi smoothing.
3. Geometric multigrid CG uses serial coordinate interpolation, transpose restriction, Galerkin operators and symmetric Jacobi sweeps.

CG uses relative tolerance 1e−12 and at most 500 iterations. SciPy CG uses atol=0. The existing AMGCL wrapper rejects reported errors above twice the requested tolerance. A failure stops that worker and retains the diagnostic in worker.log.

Local 64² checks used five steps, one and two threads. SciPy flow comparisons were exactly equal. Geometric and PyAMG matched across flow thread counts. All three iterative implementations differed from direct LU even on the common RHS, consistent with finite Krylov stopping tolerance and different arithmetic. The largest fixed-RHS absolute discrepancy was 1.868394328141676e−12 (PyAMG). AMGCL also differed across thread counts by up to 2.4704359651711583e−15 in step-five pressure. AMGCL 1.5.0 builtin.hpp uses a compensated sum in serial and combines thread-local partial sums in parallel, changing floating-point order. This is a plausible source, not a proof of sole cause. PARDISO was unavailable in this environment. No performance conclusions follow from these local checks.
