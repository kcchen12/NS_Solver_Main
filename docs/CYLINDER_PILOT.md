# SOL pilot follow-up

## What the pilot establishes

The supplied 512² pilot (configuration 5af5e62d6a5050802062a68d28aac618a878780bf17b50fa8e901e9a5cac8217) has 18 successful status rows on sc003, AMD EPYC 7713, eight allocated CPUs. One repetition gave 83.7505 ms/step with NumPy/SciPy, 81.0916 ms with OpenMP/PARDISO 1/1 and 38.8402 ms with 8/8. Thus 8/8 is 2.1563× versus serial and 2.0878× versus the same backend at 1/1. One sample cannot estimate repeat variability.

The serial maximum absolute divergence was 1.9539290611798146 at step 101 and 1.6851536803256715 at step 200. All seven coupled or serial histories have essentially the same range. The largest divergence **difference** versus serial in the short algorithm checks was 1.01682551267857e−13. Numerical agreement between implementations does not establish local conservation.

[operators.divergence](../src/solver/operators.py) computes the signed face flux difference per cell area, (uᵢ₊₁ − uᵢ)/Δxᵢ + (vⱼ₊₁ − vⱼ)/Δyⱼ. [The worker](../benchmarks/cylinder_worker.py) takes the maximum absolute value over **all** cells after [step](../src/solver/projection.py), including the body and outer boundary. The pressure residual instead tests the linear system before pressure BC writes. The outlet uses prescribed pressure rows, so no divergence constraint is imposed by those equations. Explicit Neumann pressure copies and post-correction velocity updates can also alter edge cells.

### Local one-step check against the supplied pilot

A serial 512² validation step reproduced the recorded dt (0.015350877192982004) and divergence maximum (14.3271656904388) exactly. The final peak was at zero-based (113,259), center (−0.43421052631579027,0.2), on a cell with both masked and open faces. The replay also evaluated a separate correction on copies using raw pressure.

| Stage | Global maximum absolute divergence | Signed divergence at final peak |
|---|---:|---:|
| Predictor | 19.16379582081408 | −17.89020567320936 |
| Copy corrected using raw pressure | 0.0004618398652001164 | −2.398081733190338e−14 |
| Actual correction after pressure BC | 0.0004991451742891364 | −2.398081733190338e−14 |
| Post-correction velocity BC | 0.0004991451742891364 | −2.398081733190338e−14 |
| Stationary IBM forcing | 14.3271656904388 | −14.3271656904388 |
| Final IBM enforcement | 14.3271656904388 | −14.3271656904388 |

The stationary [IBM](../src/solver/ibm.py) sets masked velocities to zero after projection. In a cell with mixed faces that changes only some face fluxes. There is no subsequent projection. This produces a real local continuity defect on the full Cartesian stencil. The all-cell maximum is accurate but gives a misleading picture of the open interior if interpreted as a bulk error. At step 1 the open interior maximum was 1.361133428190442e−13, edge maximum 0.0004991451742891364, fully masked maximum zero and net external flux −1.1639655126100742e−9. Small net flux can mask cancelling local errors. The peak was at the interface in all five small 128² checks too.

The downloaded CSVs have no cell indices or intermediate fields. Confirm the location on **steps 101–200** with the replay below. Retain the original metric. If the open interior or boundary dominates later, inspect those stages independently. Assess force and flux sensitivity under refinement before considering any change to the coupling scheme.

## Isolated SOL checkout

The local bundle contains the reports and diagnostic commits based on f114a38. [Transfer it](https://docs.rc.asu.edu/transferring-to-supercomputer/) once from the Windows repository root, substituting your ASURITE username.

```powershell
scp .\output\cylinder-diagnostics.bundle ASURITE@sol.asu.edu:~/cylinder-diagnostics.bundle
```

From the existing SOL repository root with the pilot Python environment, compiler and oneMKL settings active, run the following in Bash. Keep this shell for subsequent commands. Set NS_PYTHON to the actual pilot interpreter if it was not activated. A fresh scratch directory protects the running campaigns. No checkout switch or merge is needed.

```bash
export NS_PYTHON="${NS_PYTHON:-$(command -v python)}"
export NS_CYL_ROOT="$(mktemp -d "/scratch/$USER/cylinder-followup.XXXXXXXX")"
echo "$NS_CYL_ROOT"
git bundle verify "$HOME/cylinder-diagnostics.bundle"
git fetch "$HOME/cylinder-diagnostics.bundle" refs/heads/feature/cylinder-diagnostics
git worktree add --detach "$NS_CYL_ROOT/code" FETCH_HEAD
cd "$NS_CYL_ROOT/code"
"$NS_PYTHON" -c 'import numpy, scipy; print(numpy.__version__, scipy.__version__)'
```

### Untimed serial replay

Set PILOT to the **existing** pilot directory. Supply the original steps.csv including warm-up. This command only reads that file. The replay starts at the frozen initial conditions and recomputes adaptive dt.

```bash
export PILOT=/absolute/path/to/the/512-pilot
STEPS="$PILOT/steps.csv"
if [[ ! -f "$STEPS" ]]; then STEPS="$PILOT/reports/steps.csv"; fi
srun -N1 -n1 -c1 --constraint=zen3 --cpu-bind=cores --mem=8G -t 00:20:00 \
  "$NS_PYTHON" -m benchmarks.cylinder_divergence --grid 512 --steps 200 \
  --pilot-steps "$STEPS" --out "$NS_CYL_ROOT/replay"
```

Check the printed maximum dt and divergence discrepancies against the pilot before interpreting locations. A different trajectory or peak tie can shift the argmax. In replay/reports, divergence_peaks.csv gives each final peak and divergence_stages.csv its stage history. Read the measured rows. Indices are zero-based. Interface means one to three IBM-masked faces, solid means four. Among cells with no masked faces, boundary covers the outer two layers affected by pressure/velocity updates. Interior is the remainder. The area-weighted RMS, integrated divergence and net external flux include all cells. Compare at_final_peak across stages and delta_inf (largest absolute change anywhere) alongside regional maxima. The raw projection is a diagnostic copy only.

### Build and verify AMGCL

[AMGCL 1.5.0](https://github.com/ddemidov/amgcl/releases/tag/1.5.0) supplies headers. No global installation is needed. The following checks the pinned commit and builds the repository C++ wrapper and native flow library on a compute node. Load the same GCC module used for the pilot first if needed.

```bash
export AMGCL_HEADERS="$NS_CYL_ROOT/amgcl-1.5.0"
git clone --branch 1.5.0 --depth 1 https://github.com/ddemidov/amgcl.git "$AMGCL_HEADERS" &&
test "$(git -C "$AMGCL_HEADERS" rev-parse HEAD)" = f4614a7e9ccfe716c4c96df75dc349157229609a &&
srun -N1 -n1 -c2 --constraint=zen3 --cpu-bind=cores --mem=8G -t 00:20:00 \
  bash hpc/check_amgcl.sh
```

Continue only after the one- and two-thread numerical smoke passes. Inspect amgcl-check/reports/accuracy.csv for exact differences. The study uses CG with a zero guess, relative tolerance 1e−12 and a 500-iteration limit. Numerical acceptance explicitly allows the documented field tolerances and requires original-system residual ≤5e−10. The smoke checks every expected mode and fails if any job is unavailable, blocked or unsuccessful.

### Scaling

Reuse the verified binaries and pilot oneMKL environment. Run a short largest-grid check before committing to the weak sweep. Inspect status.csv, peak_mib, iterations, residuals and runtime under the new pilot's reports/ directory. Increase WALL if needed within your QoS. Request only supported counts on one node.

```bash
export NS_BUILD_OPENMP=0
export NS_OPENMP_LIBRARY="$NS_CYL_ROOT/build-check/flow.so"
export NS_AMGCL_LIBRARY="$NS_CYL_ROOT/build-check/amgcl.so"
bash hpc/cylinder.sh pilot --grid 724 --threads 1 8 --methods pardiso amgcl \
  --accept numerical --warmup 10 --steps 10 --repeats 1
squeue -u "$USER"
```

The following jobs include NumPy/SciPy and same-backend baselines. Strong covers fixed-RHS pressure, fixed flow and coupled scaling. Weak uses 64² through 724². Each measured sample uses steps 101–200. Adjust the methods list based on the pilot. Add `geometric amg` to the strong methods list for serial multigrid pressure comparisons if PyAMG is available.

```bash
opts=(--threads 1 2 4 8 16 32 64 128 --methods pardiso amgcl
      --accept numerical --warmup 100 --steps 100 --repeats 3)
CPUS=128 bash hpc/cylinder.sh strong --grid 512 "${opts[@]}"
CPUS=128 bash hpc/cylinder.sh weak --base 64 "${opts[@]}"
squeue -u "$USER"
```

After completion, use the printed study roots for analysis. Only analyze the new campaigns here.

```bash
for run in "$NS_CYL_ROOT"/strong-* "$NS_CYL_ROOT"/weak-*; do
  [[ -f "$run/manifest.json" && ! -d "$run/.running" ]] || continue
  srun -N1 -n1 -c1 --mem=8G -t 00:15:00 "$NS_PYTHON" -m benchmarks.cylinder_report "$run"
done
```
