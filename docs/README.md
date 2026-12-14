# Repository structure

```text
NS_Solver/
  main.py                    simulation entry point
  pyproject.toml             regression discovery
  requirements*.txt          serial and optional dependencies
  configs/                   defaults, reference case, migration manifest
  cases/
    examples/                documentation example
    furi/                    four restart campaign inputs
    tandem/                  nine spacings and two controls
    tandem_spacing_256x512/  four coarse cases, legacy TXT and archived power
  src/
    configuration/           schema, TOML, legacy parsing, driver CLI
    geometry/                shapes, pose, motion, structure, body setup
    solver/                  grid, operators, BCs, projection, IBM, RK3, simulation
    backends/                flow selection, native OpenMP, PARDISO, thread policy
    io_utils.py              field and grid serialization, legacy layout lookup
    run_output.py            output paths, logging and invocation records
  studies/                   TOML sweep runner and campaign-specific scripts
  analysis/
    single/                  aerodynamics, averages, power, automatic reports
    studies/                 manifest-based power summaries
    visualization/           field viewer, animation, geometry and grid plots
  benchmarks/                strong/weak scaling and pressure timings
  experiments/               multigrid harness, native adapter and pilot
  hpc/                       Slurm environment and submission scripts
  tools/                     conversion, prepared grids, restarts and build
  tests/                     regression and mocked launcher checks
  docs/                      guides, formulas, examples and prior reports
  output/                    generated locally on demand
    runs/
    studies/
    benchmarks/
    experiments/
  results/                   optional historical workspaces
```

The root-level TXT files, original Python script names and flat `src` imports are supported compatibility entry points. See the [migration map](MIGRATION.md).

## Execution path

1. `main.py` loads the selected inputs and applies thread policy before importing the numerical stack. `src/configuration/cli.py` resolves CLI options and geometry constraints. Run setup records effective values before grid preparation.
2. `runtime_grid.py` validates saved grid metadata or builds the configured grid. `simulation.py` creates the boundary conditions, configures immersed bodies, initializes the flow and restores restart fields and body state.
3. `projection.py` advances momentum with `rk3.py` and `operators.py`, imposes intermediate boundary and immersed velocities, solves pressure, corrects the fields and applies the post-correction boundary pass. IBM integrates loads, advances free bodies and reapplies their targets in the existing order.
4. `checkpoints.py` handles restart selection, metadata and motion histories. The driver requests the configured reports after time integration. Study launchers invoke the same driver in isolated processes.

## Extension points and remaining assumptions

`Shape` and `Pose` describe the body geometry, center and orientation. `FaceMasks.mask_at` dispatches the existing shape kernels on staggered coordinates. `ImmersedBoundary.add_shape` registers a fixed shape. Translating and structural specifications supply poses, and the structural response supplies rigid boundary velocities and records individual loads. OpenMP overrides circular mask and weight kernels and selected force and target operations. The other geometry paths use NumPy. Overlapping targets still follow insertion and body-type priority. Structural integration stays in `geometry/structure.py`.

Pressure factorization belongs to each `PoissonSolver`. The backend selector independently chooses the flow class and immersed-boundary implementation. Experimental pressure methods are injected by the research harness. Native imports and library loading remain optional.

The original configuration, reference diameter, tandem rules, checkpoint names and cylindrical surface sampling still encode cylinder conventions. The earlier symmetric 00xx mask and profile options remain available. A future dedicated airfoil implementation will need geometry-specific reference quantities, surface normals, force and moment verification, overlay and restart metadata, and validation data. No new airfoil model was added.

## References

- [Commands](../README.md), [configuration and studies](CONFIGURATION.md), [field guide](FIELDS.md), [backends](BACKENDS.md) and [validation](VALIDATION.md)
- [Mathematical formulas](math/MATHEMATICAL_FORMULAS.md)
- [Earlier branch experiments](reports/BRANCH_EXPERIMENT_REPORT.md) and [optimization notes](reports/OPTIMIZATION_NOTES.md)
- [Legacy TXT examples](examples/) and [multigrid research](../experiments/README.md)
