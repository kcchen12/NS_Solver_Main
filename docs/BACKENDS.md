# Computational backends and benchmarks

## OpenMP backend

The NumPy backend works without a compiler and remains the default. To build the
optional C library, run `python -m tools.build_openmp` with an OpenMP-capable C compiler
and runtime. On Linux, use GCC or set `CC` to a compatible compiler such as
Clang with its OpenMP runtime installed. On Windows, run from a Visual Studio
developer shell with `cl` available, or pass `--compiler path/to/gcc.exe` for
MinGW-w64 GCC. If the Windows compiler uses a separate OpenMP runtime DLL, set
`NS_OPENMP_DLL_DIR` to the directory that contains it. The build disables
floating-point contraction with GCC/Clang and uses strict floating-point mode
with MSVC. It uses no fast-math flags and requires no Python build packages.
`--output PATH` and `NS_OPENMP_LIBRARY=PATH` allow a separate library per job.

Use `--backend openmp --threads N`. With `--threads` omitted, the backend uses
`OMP_NUM_THREADS` or one thread when the variable is unset. The simulation CLI
and benchmark workers limit BLAS teams to one thread before loading NumPy/SciPy,
and disable dynamic and nested OpenMP teams. When invoking the backend from a
Python application, call `src.backends.threading_config.configure_thread_environment()`
before importing NumPy, SciPy, or the solver. Start with `OMP_PLACES=cores`,
`OMP_PROC_BIND=spread`, and `OMP_WAIT_POLICY=PASSIVE` on an allocated node.
Confirm the allocated CPU mask and tune placement on the target hardware.

The backend releases the Python GIL in every native kernel. It uses static
OpenMP scheduling over contiguous rows and a serial cutoff for loops below
16,384 grid points. The flow kernels fuse convection, diffusion, and the RK
stage update. Two intermediate stage buffers and the pressure RHS buffer are
reused. Divergence for the pressure RHS, velocity correction, and pressure
field assignment also run in compiled loops. Stage boundaries and time steps
retain their original order. The moving-body kernels calculate circular masks
and weights, apply weighted face updates, and reduce loads and moments.
Body order, free-body advancement, noncircular geometry construction, static
force integration, boundary passes, and output retain their Python orchestration.
Use `--openmp-stage momentum` to time the flow kernels with the NumPy IBM path,
or the default `--openmp-stage full` to include the compiled IBM work.

Both flow backends use the cached SciPy pressure solver by default. The
optional oneMKL pressure backend below shares the same pressure equations.
OpenMP bandwidth and synchronization costs can limit scaling well before
100 threads, especially for smaller grids.

### Optional oneMKL pressure backend

Select it independently of the flow backend with `--pressure-backend pardiso`.
Install or load Intel's threaded oneMKL runtime. Set `NS_MKL_LIBRARY` to the
full path of `mkl_rt.2.dll` on Windows or `libmkl_rt.so.2` on Linux if it is
outside the loader's search path. Keep the matching oneMKL components and
threading runtime available. [Intel oneMKL installation](https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl-download.html)

```bash
python main.py --backend openmp --threads 4 --pressure-backend pardiso --pressure-threads 8
python -m benchmarks.pressure --flow-threads 4 --threads 1 2 4 8 --grids 256x512 512x1024
NS_REQUIRE_PARDISO=1 NS_PARDISO_SHEDDING=1 python -m pytest -q tests/test_pardiso.py
```

In PowerShell, use `$env:NS_MKL_LIBRARY = 'C:\path\to\mkl_rt.2.dll'` and
set the test variables with `$env:NS_REQUIRE_PARDISO = '1'` and
`$env:NS_PARDISO_SHEDDING = '1'`. NumPy flow can use PARDISO without a
compiled flow library. With OpenMP flow, the pressure thread count defaults
to the flow team size. With NumPy flow, it defaults to `OMP_NUM_THREADS` or one.

The pressure matrix and boundary RHS entries are identical for both backends.
The five-point finite-volume stencil has reciprocal off-diagonal sparsity on
fluid rows. Nonuniform cell sizes generally give different coefficients in
opposite directions. Dirichlet cells are identity rows with prescribed zero
RHS. An all-Neumann system has a constant null space before the reference
pressure is pinned. The pin replaces only the first row, making the stored
pattern asymmetric while keeping its neighbors' equations. Identity rows
also prevent treating the signed full matrix as positive definite. PARDISO
therefore uses real nonsymmetric LU (type 11), zero-based CSR, and the fixed
64-bit integer API. It analyzes and factorizes once per solver instance, then
reuses the factors for each single-RHS solve. Changes to the grid or pressure
boundary configuration require a new solver instance.

Flow regions end before pressure begins. The CLI and benchmark set BLAS
threads to one, disable nested teams and dynamic resizing, and make idle
OpenMP workers wait passively. PARDISO temporarily sets its MKL thread budget
on the calling thread and restores it after each phase. With a Linux GCC flow
build, the default MKL threading layer is GNU. Set `MKL_THREADING_LAYER=INTEL`
for a compatible Intel OpenMP flow build. Python callers should call
`configure_thread_environment(pardiso=True)` before importing NumPy, SciPy,
or loading either runtime.

The pressure benchmark holds the flow team fixed and runs each sample in a
fresh process. It reports assembly, PARDISO symbolic analysis, numeric
factorization, native solves, full pressure-call time, total step time, and
process memory peaks. SciPy's factorization timing includes its symbolic work.
The first PARDISO analysis can include runtime initialization. PARDISO's
internal peak estimate and the process high-water mark are separate metrics.
The CSV reports speedup against SciPy at the same flow thread count and
efficiency relative to one PARDISO thread. The JSONL log preserves completed
samples if a benchmark is interrupted.

For an iterative alternative, remove the prescribed-zero cells and the
Neumann pin from the unknowns, then multiply each remaining equation by its
negative cell area. The active system is symmetric positive definite: each
shared face contributes a positive conductance and the prescribed values
ground the active block. Conjugate gradients with an AMG preconditioner can
then solve the existing equations. Check convergence against the residual
of the original, unweighted system, especially on highly stretched grids.
[PyAMG V-cycle preconditioning](https://pyamg.readthedocs.io/en/latest/generated/pyamg.multilevel.html)

### Numerical validation

```bash
NS_REQUIRE_OPENMP=1 python -m pytest -q tests/test_openmp.py
NS_REQUIRE_OPENMP=1 NS_OPENMP_SHEDDING=1 python -m pytest -q tests/test_openmp.py
```

In PowerShell, set these variables with `$env:NS_REQUIRE_OPENMP = '1'` and
`$env:NS_OPENMP_SHEDDING = '1'`. The short suite compares the NumPy,
one-thread native, and multithreaded native paths for stationary, rotating,
prescribed oscillating, and freely moving cylinders. It checks velocity,
pressure, drag and lift, pressure linear-system residuals before boundary
overwrites, divergence, boundary flux, and motion state. The longer test
compares a settled lift-spectrum peak using its frequency-bin resolution.
It is intended for backend agreement. Grid convergence and agreement with
physical reference data are separate questions.

### Strong and weak scaling

```bash
python -m benchmarks.openmp --threads 1 2 4 8 --grids 256x512 512x1024 --outdir output/benchmarks/local-openmp
```

The defaults sweep 1, 2, 4, 8, 16, 32, 64, and 100 threads. Strong scaling
uses fixed grids through 768 × 1536 by default. Weak scaling grows both
dimensions approximately with the square root of the thread count, starting
at 128 × 128. The domain and step count remain fixed, so weak scaling measures
throughput at comparable cells per thread and the final simulated times can
differ. The default cases are stationary and prescribed oscillating cylinders.
Use `--cases`, `--scaling`, `--weak-base`, `--steps`, `--warmup`,
`--repeats`, and `--stages` to tailor the campaign. Choose a fresh output
directory for each run.

The benchmark runs each measurement in a fresh process. It times
initialization and warm steady-step wall time separately. Compilation,
library loading, warm-up steps, file operations, and plot generation are
outside the timed step loop. The CSV includes component timings,
peak process resident memory on Linux or peak working set on Windows,
field and coefficient discrepancies against the same-grid NumPy result,
and the measured pressure-solve fraction. The one-thread NumPy-to-native
ratio isolates compilation and memory changes. The same-grid native one-thread
to multithreaded ratio measures threading gains for that backend. Strong
efficiency divides this latter ratio by thread count. Weak efficiency compares
elapsed time against the one-thread weak base. The CSV gives the pressure-only
speedup ceiling of `1/f` for each run and the Amdahl estimate
`1 / (f + (1 - f)/N)` for each stage's same-grid one-thread baseline. Both
assume the pressure cost stays fixed and all other work is ideally scalable.
