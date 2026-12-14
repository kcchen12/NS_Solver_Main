# Multigrid pressure investigation

These programs run research solvers against the existing CFD time step. NumPy
and OpenMP still select the same flow kernels, and SciPy and PARDISO remain the
pressure options in the simulation CLI.

## Equivalent pressure system

Let `F` be the active cell set after removing prescribed-zero pressure cells.
For all-Neumann boundaries, also remove the pressure pin at cell zero. The
existing solver sets those entries of the right-hand side to zero and enforces
each value with an identity row. Removing the associated rows and columns is
exact because the removed unknowns are zero. The Neumann pin still replaces
only the original first equation. No mean correction or new compatibility
condition is applied. Reconstruction inserts zeros before the existing explicit
post-solve pressure boundary pass.

For the positive cell-area matrix `V = diag(dx[i] dy[j])` on active cells,
the equivalent system is `K = -V A[F,F]`, with right-hand side `-V b[F]`.
The conductance of a shared face is the face length divided by the distance
between cell centers. It is the same in both adjacent rows after weighting,
even on a stretched grid. Every interior face contributes
`g (x_i - x_j)^2` to the quadratic form, and every edge to a removed cell
contributes `g x_i^2`. Neumann domain edges contribute no outside coupling.
The five-point grid connects each active component to at least one grounded
edge for the supported rectangular boundary configurations. The quadratic
form is therefore positive for every nonzero active vector.

The validation harness checks symmetry and positive eigenvalues on small
uniform and stretched matrices with outflow Dirichlet, farfield Dirichlet,
and a pure Neumann pin. Each iterative solve uses a weighted relative
tolerance of `1e-12` and also checks
`||A phi - b||∞ / max(1, ||b||∞) <= 5e-10` on the original system.
Warm starts reuse the preceding raw active solution before explicit boundary
writes. Each experiment builds one hierarchy per matrix and reuses it for
every time step.

## Methods and reproduction

Run from the repository root. The historical active-block pilot is available with `python experiments/iterative_pilot.py` and saves `output/experiments/iterative_pilot.json`. Install PyAMG in the experiment environment. The production CLI exposes SciPy and PARDISO. Choose fresh benchmark output directories for each invocation.

- **SciPy** uses the existing cached sparse direct factorization.
- **PARDISO** uses the existing cached oneMKL analysis and factorization,
  with a separate thread budget for the solve.
- **PyAMG-CG** uses a smoothed-aggregation V-cycle with symmetric smoothing
  and SciPy CG. This gives a portable convergence baseline. [PyAMG documentation](https://pyamg.readthedocs.io/en/latest/generated/pyamg.aggregation.html)
- **AMGCL-CG** uses native OpenMP CSR operations, smoothed aggregation, and
  matched damped-Jacobi smoothing before and after coarse correction. The
  optional C++ experiment builds with the AMGCL headers and without Boost.
  [AMGCL backend design](https://github.com/ddemidov/amgcl/blob/master/docs/design.rst)
- **Geometric CG** uses coordinate-based bilinear interpolation between
  selected cell centers, transposed restriction, Galerkin coarse operators,
  and damped-Jacobi smoothing. This is a serial SciPy sparse prototype.

Other Sol candidates include Ginkgo's OpenMP executor with its PGM hierarchy
and hypre's CPU BoomerAMG. Ginkgo offers a native shared-memory route. For
BoomerAMG, build with OpenMP, choose a CG-compatible symmetric smoother,
and measure the effect of threading the chosen setup and solve components.
For stretched grids, structured semicoarsening or line relaxation is a
separate geometric alternative to the isotropic coarsening in this pilot.
These candidates were reviewed through their documentation. The measured
native shared-memory implementation here is AMGCL.
[Ginkgo PGM example](https://ginkgo-project.github.io/ginkgo-generated-documentation/doc/develop/multigrid_preconditioned_solver.html)
[BoomerAMG](https://hypre.readthedocs.io/en/latest/solvers-boomeramg.html)
[hypre structured multigrid](https://hypre.readthedocs.io/en/latest/api-sol-struct.html)

With PyAMG, SciPy 1.14 or later, and oneMKL available in the experiment environment,
run the Python-only comparison and the long cylinder wake check as follows.

```bash
python experiments/pressure_multigrid.py --outdir output/experiments/multigrid
python experiments/validate_multigrid.py --method amg --shedding --out output/experiments/multigrid/amg-validation.json
```

For the native experiment, unpack AMGCL 1.5.0 in `$AMGCL_HEADERS`, then build
and pass the optional library. On Windows with MinGW-w64, omit `-fPIC` and use
a `.dll` output name. The existing native flow library is used by default.
Pass `--flow-threads 0` to run with NumPy flow instead.

```bash
mkdir -p output/experiments
g++ -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC -I"$AMGCL_HEADERS" \
    experiments/amgcl_pressure.cpp -o output/experiments/amgcl_pressure.so
python experiments/pressure_multigrid.py --methods scipy pardiso amg geometric amgcl \
    --amgcl-library output/experiments/amgcl_pressure.so --native-threads 1 4 8 --outdir output/experiments/multigrid-native
python experiments/validate_multigrid.py --method amgcl --threads 4 --shedding \
    --library output/experiments/amgcl_pressure.so --out output/experiments/multigrid-native/amgcl-validation.json
```

Each sample runs in a fresh process at a fixed flow thread count, times setup
and stepping separately, and emits raw repeated timings, iteration counts,
residuals, and process memory. The hierarchy timing includes any lazy library
initialization on the first call. The timed iterative pressure call includes
the final original-system residual check, and native AMGCL also includes the
copy between Python and its reusable C++ vectors.

## Local benchmark results

Windows x86-64, PyAMG 5.4.1, AMGCL 1.5.0 built with GCC 16.2 and OpenMP,
and oneMKL 2024.2.1. Each row summarizes three fresh-process repeats with
four flow threads, four warm-up steps, and 16 timed stationary-cylinder steps.
The range is the observed minimum to maximum total time. Pressure time and
peak process memory are medians. The raw table includes all cold and warm
configurations and the one-, four-, and eight-thread AMGCL runs.

| Grid | Method | Pressure (s) | Total (s), median [range] | Peak (MiB) |
|---|---|---:|---:|---:|
| 128 × 256 | SciPy | 0.099 | 0.140 [0.140–0.146] | 108 |
| 128 × 256 | PARDISO, 8 threads | 0.094 | 0.139 [0.127–0.155] | 119 |
| 128 × 256 | PyAMG, warm | 1.120 | 1.165 [1.088–1.165] | 87 |
| 128 × 256 | Geometric, warm | 0.613 | 0.655 [0.586–0.686] | 79 |
| 128 × 256 | AMGCL, 4 threads, cold | 0.451 | 0.491 [0.490–0.496] | 83 |
| 256 × 512 | SciPy | 0.391 | 0.528 [0.495–0.543] | 287 |
| 256 × 512 | PARDISO, 8 threads | 0.376 | 0.512 [0.482–0.555] | 280 |
| 256 × 512 | PyAMG, warm | 5.708 | 5.863 [5.473–5.874] | 148 |
| 256 × 512 | Geometric, warm | 4.269 | 4.403 [4.331–5.306] | 136 |
| 256 × 512 | AMGCL, 8 threads, warm | 1.751 | 1.903 [1.677–1.929] | 146 |

On 256 × 512, typical one-time assembly was about half a second for both
direct methods. SciPy's combined factorization took 0.609 s. PARDISO analysis
and factorization took 0.700 s and 0.075 s. The iterative weighted CSR setup
is separate in the CSV. The warm PyAMG, geometric, and eight-thread AMGCL
hierarchy measurements were 0.491 s, 0.046 s, and 0.032 s, respectively.

On the larger grid, warm starts changed the mean iteration count from
22.06 to 19.94 for PyAMG, from 29.44 to 26.00 for geometric CG, and from
20.69 to 18.19 for AMGCL. Eight-thread warm AMGCL improved pressure time
by 1.45× over one-thread warm AMGCL, at about 18% pressure parallel efficiency.
It used about half the process memory of the direct methods but took 3.7× as
long as PARDISO for the complete time stepping test. On the smaller grid,
four-thread cold AMGCL had the fastest iterative median, despite more
iterations than the warm runs. The small-grid results do not establish a
consistent wall-time gain from warm-starting native AMGCL.

The iterative methods remain research options because repeated pressure
solves were materially slower on both grids. Sol performance and larger-grid
memory crossover remain unmeasured.

## Numerical results

All three prototypes passed the six matrix checks and four short cylinder
trajectories. AMGCL also passed at eight pressure threads. Across the short
runs, maximum absolute differences from SciPy were (3.51 × 10⁻¹⁴) in
velocity, (3.96 × 10⁻¹³) in pressure, (2.55 × 10⁻¹³) in divergence,
(5.02 × 10⁻¹⁵) in net boundary flux, (9.16 × 10⁻¹³) in drag coefficient,
and (1.55 × 10⁻¹²) in lift coefficient. The largest normalized residual
of the original system was (5.84 × 10⁻¹³).

PyAMG, four-thread AMGCL, and SciPy each gave a Strouhal number of 0.171380
over the same 3,462-step stationary-cylinder run. Settled mean drag and lift
standard deviation agreed to the specified tolerance. For a sampled PCG
convergence trace, warm-starting PyAMG lowered the starting weighted residual
from 1.0 to 0.203, and both solves took 14 iterations. The validation JSON
records the trace and original-system residual checks.
