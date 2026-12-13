# NS_Solver

`NS_Solver` is a 2-D incompressible Navier-Stokes solver for box-domain flow. It uses a staggered MAC grid, configurable boundary conditions, optional immersed-boundary cylinder geometry, nonuniform center-focused meshes, and lightweight post-processing helpers. The default NumPy backend runs in one process. The optional OpenMP backend shares one grid across threads on one node.

## Overview

With `auto_generate_aero_report = true`, enable
`auto_include_harvested_power = true` in `post_config.txt` to include free-Y
damper mean/peak power and integrated energy in `aero_report.txt`. Both
tandem cylinders and their combined total are reported in solver units.
The energy integral covers the full available motion history, including
startup. Every-step velocity monitors are preferred; saved snapshot
velocities provide a fallback. Standalone analysis supports
`python analyze_aerodynamics.py --include-harvested-power`.

- Solves incompressible flow with a fractional-step / projection method
- Uses SSP-RK3 time integration
- Uses a staggered Cartesian finite-volume layout
- Supports configurable `inflow`, `farfield`, `outflow`, `wall`, and `periodic` boundaries
- Supports optional immersed-boundary cylinder cases
- Supports uniform and nonuniform 2-D grids
- Can generate grid-spacing plots, coefficient-history plots, and aerodynamic reports after a run

Additional notes live in [docs/README.md](docs/README.md).

## Repo Files

- [main.py](/Users/Carolyn/Desktop/NS_Solver_Claude/main.py): main solver entry point
- [config.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/config.txt): run configuration
- [experimental_config.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/experimental_config.txt): experimental cylinder configuration
- [post_config.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/post_config.txt): post-processing configuration
- [pre_generate_grid.py](/Users/Carolyn/Desktop/NS_Solver_Claude/pre_generate_grid.py): standalone prepared-grid generator
- [analyze_aerodynamics.py](/Users/Carolyn/Desktop/NS_Solver_Claude/analyze_aerodynamics.py): aerodynamic coefficient and Strouhal-style analysis
- [time_average_snapshots.py](/Users/Carolyn/Desktop/NS_Solver_Claude/time_average_snapshots.py): time-averaged mean and RMS field extraction from snapshots
- [view_snapshot_viewer.py](/Users/Carolyn/Desktop/NS_Solver_Claude/view_snapshot_viewer.py): snapshot and coefficient-history plotting

## Quick Start

The solver defaults to `configs/reference.toml`. Use `--config PATH.toml`
to select a case. See [refactor progress and TOML migration](REFACTOR_PROGRESS.md)
for override precedence, migrated configurations, and legacy TXT support.

Typical setup:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

Use explicit run, experimental, and post configs:

```bash
python main.py --config config.txt --experiment-config experimental_config.txt --post-config post_config.txt
```

Run locally with OpenMP after building the optional library:

```bash
python build_openmp.py
python main.py --backend openmp --threads 4
```

## Setup

Requirements:

- Python 3
- `numpy`
- `scipy`
- `matplotlib`
- `h5py`
- `pytest`
- `mpi4py` is optional for the existing MPI utilities. The OpenMP solver runs as a single process.

## OpenMP backend

The NumPy backend works without a compiler and remains the default. To build the
optional C library, run `python build_openmp.py` with an OpenMP-capable C compiler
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
Python application, call `src.threading_config.configure_thread_environment()`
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
python benchmark_pressure.py --flow-threads 4 --threads 1 2 4 8 --grids 256x512 512x1024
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
python benchmark_openmp.py --threads 1 2 4 8 --grids 256x512 512x1024 --outdir output/local-openmp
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

### ASU Sol

ASU documents standard Sol nodes with 128 Slurm-allocatable CPUs. Select a
partition and QoS available to your account and confirm the CPU and memory
limits before submitting. Load the compiler and activate the Python environment
in the submission shell, then submit from the repository root. [Sol hardware](https://docs.rc.asu.edu/supercomputer-hardware/) · [Partitions and QoS](https://docs.rc.asu.edu/partitions-and-qos/) · [Requesting resources](https://docs.rc.asu.edu/requesting-resources/)

```bash
sbatch --cpus-per-task=32 --mem=16G --time=02:00:00 scripts/sol_openmp_sim.sbatch --config config.txt
sbatch --cpus-per-task=100 --mem=32G --time=04:00:00 scripts/sol_openmp_bench.sbatch
sbatch --cpus-per-task=32 --mem=32G --time=04:00:00 scripts/sol_openmp_bench.sbatch --pressure-benchmark
```

Both scripts request one task on one node, place one hardware thread per core,
and launch the task with core binding. They compile into the job output
directory by default. Set `NS_BUILD_OPENMP=0` to reuse a library on a compatible
node, `NS_PYTHON` to select an interpreter, or `NS_RUN_ROOT` to choose the output
directory. Use standard `sbatch` flags to override the allocation and output
log. The simulation script directs snapshot and automatic analysis output to
separate directories for each job. The benchmark script runs the default thread counts that fit the allocation,
and accepts additional benchmark arguments after its filename. Simulation
snapshots or benchmark CSV, metadata, and plots go under
`output/sol-openmp-JOBID/` by default. For comparable results, record the
node type, CPU allocation, compiler and runtime, and keep all thread counts
within the same node allocation.

Load oneMKL in the submission environment for `--pressure-benchmark` or
when forwarding `--pressure-backend pardiso` to the simulation script.

## Config Files

The project now uses three config files on purpose:

- [config.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/config.txt): how the simulation runs
- [experimental_config.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/experimental_config.txt): optional experimental cylinder controls
- [post_config.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/post_config.txt): which derived plots/reports get generated after the run

Examples are provided in [config_example.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/docs/examples/config_example.txt), [experimental_config_example.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/docs/examples/experimental_config_example.txt), and [post_config_example.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/docs/examples/post_config_example.txt).

### Run Config

Core grid and physics:

- `nx`, `ny`: cell counts
- `lx`, `ly`: domain size
- `re`: Reynolds number
- `t_end`: end time
- `cfl`: target CFL
- `save_dt`: snapshot interval
- `outdir`: snapshot/grid output directory

Grid control:

- `uniform_grid`: `true` for uniform, `false` for nonuniform
- `grid_beta_x`, `grid_beta_y`: tanh stretch strength in each direction for nonuniform grids
- `grid_uniform_x_start`, `grid_uniform_x_end`: explicit x-bounds of the uniform core for nonuniform grids
- `grid_uniform_y_start`, `grid_uniform_y_end`: explicit y-bounds of the uniform core for nonuniform grids

Boundary conditions:

- `bc_left`, `bc_right`, `bc_bottom`, `bc_top`
- `inflow_u`, `inflow_v`, `inflow_w`
- `wall_slip_mode`
- `wall_penetration`
- `wall_normal_velocity`
- `outflow_mode`
- `outflow_speed`

Cylinder / immersed boundary:

- `cylinder`
- `cylinder_center_x`, `cylinder_center_y`
- `cylinder_radius`
- `re_is_cylinder_based`
- `cylinder_rotation_mode`
- `cylinder_rotation_amplitude`
- `cylinder_rotation_frequency`
- `cylinder_rotation_phase_deg`
- `cylinder_translation_mode`
- `cylinder_translation_amplitude_percent`
- `cylinder_translation_x_percent`, `cylinder_translation_y_percent`
- `cylinder_translation_frequency`
- `cylinder_translation_phase_deg`

Initialization and runtime:

- `initial_v_perturbation_percent`: one-time startup perturbation applied to interior `v` as a percent of `inflow_u`
- `verbose`: print run diagnostics

### Experimental Config

- `enable_experimental_config`: master switch; when `false`, all other options in `experimental_config.txt` are ignored
- `truncate_y_cells`: drop this many cells from both the bottom and top y boundaries before running
- `cylinder_experiment`: body shape selector, one of `circle`, `top-indent`, `square`, `airfoil`, or `polygon`
- `cylinder_downstream`: add an optional circular cylinder downstream along +x; defaults to `false`. When `cylinder_free_y_dof = true`, both cylinders oscillate independently in Y with the same Y oscillator settings, each driven by its own IBM force. Otherwise the rear cylinder stays fixed. Motion is independent of power-monitoring options.
- `cylinder_downstream_spacing_ratio`: center-to-center spacing `L/D`, default `3.0`, where `D` is the original cylinder diameter; must be finite and greater than `1`
- `cylinder_downstream_monitor_velocity_squared`: with tandem cylinders and free Y motion enabled, write `outdir/tandem_y_velocity_squared.csv` every step and save `outdir/tandem_y_velocity_squared.png` at completion. Records each cylinder's velocity, velocity squared, and the sum of the two squared velocities. Defaults to `false`. For the shared damping coefficient `c`, total damper power is `c * (velocity_y_primary**2 + velocity_y_downstream**2)`. The primary-only monitor can be enabled simultaneously. Restart histories start fresh at the resumed time.
- `polygon_points`, `polygon_angle_deg`: custom body-local vertices and initial orientation when `cylinder_experiment = polygon`
- `cylinder_free_x_dof`, `cylinder_free_y_dof`, `cylinder_free_theta_dof`: enable streamwise, transverse, and/or angular spring-mass-damper motion for the selected bluff body
- `cylinder_free_x_mass`, `cylinder_free_y_mass`, `cylinder_free_x_damping`, `cylinder_free_y_damping`, `cylinder_free_x_stiffness`, `cylinder_free_y_stiffness`: spring-mass-damper parameters for the free body
- `cylinder_free_x_initial_velocity`, `cylinder_free_y_initial_velocity`: initial streamwise/transverse cylinder velocity
- `cylinder_free_y_monitor_velocity_squared`: when `true` with free Y motion, stream time, Y velocity, and Y velocity squared to `outdir/y_velocity_squared.csv` at the initial state and every solver step; include Y velocity squared in verbose diagnostics and save `outdir/y_velocity_squared.png` at completion. Defaults to `false`; enabled in the free-Y case config. The CSV is flushed every step for monitoring during a run. Each run (including a restart) writes a fresh history beginning at its initial/resumed time. This option works independently of post-processing plot settings. Velocity squared is a mechanical power proxy; constant damper power is `cylinder_free_y_damping * velocity_y_squared`.
- `cylinder_free_x_max_displacement_percent`, `cylinder_free_y_max_displacement_percent`: displacement clamp as percent of body diameter; set to `off` to disable the clamp
- `cylinder_free_x_max_speed`, `cylinder_free_y_max_speed`: speed clamp for free translation; set to `off` to disable the clamp
- `cylinder_free_x_release_time`, `cylinder_free_y_release_time`: hold the corresponding free axis fixed until this simulation time; `0` releases immediately
- `cylinder_free_theta_inertia`, `cylinder_free_theta_damping`, `cylinder_free_theta_stiffness`: torsional oscillator parameters for angular body motion
- `cylinder_indent_width`, `cylinder_indent_depth`

To simulate two cylinders in tandem, set `enable_experimental_config = true`,
`cylinder_downstream = true`, and `cylinder_downstream_spacing_ratio = 3.0`
in `experimental_config.txt`. With `cylinder = true` in the main config and
`cylinder_experiment = circle`, this places an equal-diameter cylinder
at `(x_original + 3D, y_original)`, using the original reference center. Both
cylinders must fit strictly inside the domain. Free Y motion applies to both;
prescribed motion and free X/angular motion apply only to the primary body.
Snapshot metadata records both geometries, individual Y states, and forces for restart.
Existing surface-force
coefficient analysis measures the original cylinder; IBM force totals include
both bodies. Body contact/collision dynamics are not modeled.

### Post Config

- `plot`: save the standard end-of-run result figure
- `auto_generate_grid_spacing`: automatically generate `results/grid.png`
- `auto_generate_coeff_history`: automatically generate `results/coeff_history.png`
- `auto_generate_aero_report`: automatically generate `results/aero_report.txt`
- `auto_generate_shedding_spectrum`: automatically generate `results/shedding_spectrum.png`
- `auto_generate_y_oscillation_strouhal`: automatically generate `results/y_oscillation_strouhal.png`
- `auto_generate_drag_decomposition`: automatically generate `results/drag_decomposition.csv`
- `auto_generate_drag_decomposition_plot`: automatically generate `results/drag_decomposition.png`
- `auto_generate_pressure_coefficient_theta`: automatically generate `results/pressure_coefficient_theta.csv` and `results/pressure_coefficient_theta.png`
- `auto_generate_time_averaged_fields`: automatically generate `results/time_averaged_fields.npz`
- `auto_generate_time_averaged_plots`: automatically generate `results/time_averaged_fields.png`
- `auto_generate_restart_interpolation`: automatically interpolate the latest snapshot onto a finer restart grid
- `restart_interpolation_method`: `linear` or `cubic`
- `restart_interpolation_nx`, `restart_interpolation_ny`: target restart-grid cell counts; `0` defaults to twice the runtime resolution
- `restart_interpolation_outdir`, `restart_interpolation_filename`: where to save the interpolated restart snapshot
- `restart_interpolation_write_grid`: write matching prepared-grid metadata beside the restart snapshot
- `auto_generate_ibm_forcing`: automatically generate `results/ibm_forcing.png` from the latest snapshot
- `auto_generate_vorticity_video`: automatically generate `results/vorticity.gif` from all saved snapshots
- `auto_vorticity_video_frame_stride`: use every `n`th snapshot when building the vorticity GIF
- `draw_cylinder_overlay`: draw the cylinder/body outline on generated flow plots and GIFs
- `surface_force_sample_offset_factor`: near-cylinder offset used by surface-stress aerodynamic post-processing
- `auto_coeff_t_min`: minimum time for automatic coefficient-history plotting
- `auto_aero_t_min`: minimum time for automatic aerodynamic analysis
- `auto_shedding_spectrum_t_min`: minimum time for the automatic Fourier shedding spectrum; defaults to `auto_aero_t_min` if omitted
- `auto_shedding_spectrum_window`: Fourier taper, `none` (default) or `hann` (`hanning` is an alias)
- `auto_shedding_spectrum_num_windows`: positive integer number of Fourier segments to average; defaults to `1`
- `auto_aero_stats_t_min`: minimum time for automatic drag/lift statistics

For example, set `auto_shedding_spectrum_window = hann` and
`auto_shedding_spectrum_num_windows = 4` in `post_config.txt`, or pass
`--auto-shedding-spectrum-window hann --auto-shedding-spectrum-num-windows 4`.
After time trimming and any uniform resampling, the spectrum uses equal-length,
non-overlapping segments, subtracts each segment's mean, applies the taper,
and averages their power spectra with taper-energy normalization. Any remainder
(fewer samples than the number of windows) is discarded from the end.
Each segment needs at least eight samples. More segments smooth the spectrum
but reduce frequency resolution; one Hann window tapers the entire selected
record. These options also work as `window` and `num_windows` arguments to
`plot_shedding_spectrum()` and leave other aerodynamic frequency estimates unchanged.

## Runtime Notes

### Initial Perturbation

`initial_v_perturbation_percent` is easy to miss but useful for wake development studies and vortex-shedding startup tests.

If:

- `inflow_u = 1.0`
- `initial_v_perturbation_percent = 2.0`

then the solver applies a one-time interior perturbation of:

```text
dv = 0.02 * inflow_u = 0.02
```

This does not permanently change the configured boundary condition values. It only seeds the initial interior field.

### Nonuniform Grid

The current nonuniform grid uses a uniform central core with tanh-stretched outer regions.

- `beta_x` and `beta_y` control how strongly the outer regions stretch away from the core
- `grid_uniform_x_start` and `grid_uniform_x_end` define the flat-spacing core in `x`
- `grid_uniform_y_start` and `grid_uniform_y_end` define the flat-spacing core in `y`
- When the `y` domain is symmetric about `0`, the nonuniform `y` core must also be symmetric

Prepared grid metadata is saved automatically into `outdir` as either:

- `uniform_grid.npz`
- `nonuniform_grid.npz`

## Prepared Grid Generation

Generate prepared grid metadata without running the full solve:

```bash
python pre_generate_grid.py
```

Generate a nonuniform prepared grid:

```bash
python pre_generate_grid.py --grid-type nonuniform --beta-x 2.5 --beta-y 2.0 --uniform-x-start 6.0 --uniform-x-end 10.0 --uniform-y-start 3.5 --uniform-y-end 6.5
```

Common options:

- `--nx`, `--ny`, `--lx`, `--ly`
- `--grid-type uniform|nonuniform`
- `--beta-x`, `--beta-y`
- `--uniform-x-start`, `--uniform-x-end`
- `--uniform-y-start`, `--uniform-y-end`
- `--outdir`
- `--output-name`

## Outputs

Common outputs:

- `output/snap_*.npz`: solution snapshots
- `output/uniform_grid.npz` or `output/nonuniform_grid.npz`: prepared grid metadata
- `results/result.png`: standard flow plot from `main.py` when `plot = true` in `post_config.txt`
- `results/grid.png`: physical grid / spacing plot
- `results/aero.csv`: coefficient and force history
- `results/drag_decomposition.csv`: pressure and viscous force/coefficient history
- `results/drag_decomposition.png`: pressure and viscous force/coefficient plot
- `results/coeff_history.png`: drag/lift history figure
- `results/aero_report.txt`: aerodynamic summary report

## Post-Processing

### Grid Spacing Plot

Enable in [post_config.txt](/Users/Carolyn/Desktop/NS_Solver_Claude/post_config.txt):

```text
auto_generate_grid_spacing = true
auto_generate_vorticity_video = true
auto_vorticity_video_frame_stride = 5
```

This produces `results/grid.png` with:

- the physical grid
- point concentration / cell density
- spacing curves

### Coefficient History Plot

Generate it manually from the viewer:

```bash
python view_snapshot_viewer.py --plot-coeffs --save coeff_history.png
```

Useful viewer options:

- `--coeff-file`
- `--coeff-indir`
- `--coeff-t-min`
- `--save`

### IBM Forcing Plot

Generate a one-command IBM forcing visualization (x-component, y-component, magnitude):

```bash
python view_snapshot_viewer.py --plot-ibm --save ibm_forcing.png
```

Or for a specific snapshot:

```bash
python view_snapshot_viewer.py output/snap_005.0000.npz --plot-ibm --save ibm_forcing.png
```

### Aerodynamic Analysis

Run directly:

```bash
python analyze_aerodynamics.py --indir output --config config.txt --use-cylinder-diameter --t-min 1.0 --save-series results/aero.csv --save-report results/aero_report.txt
```

This script computes:

- force histories
- `C_d` and `C_l`
- a dominant lift frequency / Strouhal-style estimate
- summary statistics in a text report

Useful analysis options:

- `--indir`
- `--pattern`
- `--config`
- `--probe-x`, `--probe-y`
- `--u-ref`
- `--length-scale`
- `--use-cylinder-diameter`
- `--cylinder-radius`
- `--t-min`
- `--f-min`, `--f-max`
- `--save-series`
- `--save-report`

### Time-Averaged Fields

Run directly:

```bash
python time_average_snapshots.py --indir output --t-min 1.0 --save-name time_averaged_fields.npz --plot
```

This script saves:

- `u_mean`, `v_mean`, `p_mean`
- `u_rms`, `v_rms`
- `xc`, `yc`
- `t_start`, `t_end`, `n_snapshots`, `averaging_duration`

## Snapshot Viewer

Examples:

```bash
python view_snapshot_viewer.py --list
python view_snapshot_viewer.py -k p --save pressure.png
python view_snapshot_viewer.py output/snap_005.0000.npz -k u --save velocity.png
```

Useful viewer options:

- `-k`, `--key`
- `-s`, `--slice`
- `-c`, `--comp`
- `--save`
- `--x-scale`
- `--y-scale`
- `--plot-coeffs`

## Notes

- The README now reflects the current split-config workflow
- There is no `evaluate_strouhal.py` in this repo; use [analyze_aerodynamics.py](/Users/Carolyn/Desktop/NS_Solver_Claude/analyze_aerodynamics.py) for current frequency/report analysis
