# NACA0012 findings for GPT review

16 December 2026 · NS_Solver_Main · branch `feature/naca0012-flow-control` · code reviewed at `0f24577`

**Decision requested from GPT** — Recommend the smallest diagnostic experiment that can isolate the source of the mass imbalance before we change the solver or expand the flow-control study. Please distinguish measured facts, possible explanations and tests that would rule out each explanation.

## Research status

The implementation passes the required software checks. **Hold off on interpreting aerodynamic loads, separation locations or control effectiveness.** In the uncontrolled flapping test, the final net outward flux was negative by 4.04% of nominal inlet flow. The 10° stationary test also showed strong sensitivity to time stepping and mesh spacing.

The research objective is to study unsteady separation and active flow control on a flapping NACA0012. The repository now includes a closed-edge profile, prescribed heave and pitch, coordinated motion, surface stress extraction, reversal indicators, balanced blowing and suction, and paired studies. A channel interface exists for possible Tesla-valve coupling. No validated channel geometry, resistance law or pressure feedback model is available.

## What the test results establish

| Run | Passed | Failed | Skipped |
|---|---:|---:|---:|
| NumPy quick | 17 | 0 | 0 |
| OpenMP quick, four threads | 17 | 0 | 0 |
| Full regression | 281 | 0 | 10 |

Eight skips resulted from unavailable oneMKL PARDISO. These cover one airfoil comparison, three pressure matrix and factor-reuse checks, and four coupled cylinder cases. Two opt-in long cylinder wake tests were disabled, one each for OpenMP and PARDISO. The skips leave PARDISO and long-duration wake behavior unverified. The tested NumPy and OpenMP paths used SciPy pressure solves. SOL submission was tested with a local mock only.

The checks covered geometry, analytical rigid velocities, SSP-RK3 stage times, periodicity, restart agreement and backend agreement. Zero-incidence lift stayed within about 2 × 10⁻¹⁵ of zero in a symmetric smoke run. Manufactured moving-wall skin-friction errors fell from 3.65 × 10⁻⁴ to 9.46 × 10⁻⁵ to 2.24 × 10⁻⁵ at 32, 64 and 128 cells per chord. These results verify symmetry and the extraction formula under controlled conditions. Accuracy in the computed boundary layer remains open.

## Finding 1 — Mass imbalance without actuation

The test used a 96 × 64 uniform MAC grid over a 3c × 2c domain, c = U∞ = 1, Re_c = 100, horizontal inflow, right outflow and top/bottom farfield. The quarter-chord pivot starts at (1, 1). Heave amplitude was 0.05c and pitch amplitude was 8° with a 90° phase lead. Frequency was 1 cycle per time unit. A 0.2-unit ramp preceded one period of motion. The validation test overrides the example to end at t = 1.2 and requests snapshots every 0.025.

| Diagnostic | Measured result |
|---|---:|
| Time steps / saved frames | 173 / 49 |
| Maximum advective CFL | 0.31745 |
| Maximum absolute divergence in the screened exterior | 6.04 × 10⁻¹⁴ |
| Maximum absolute divergence in cells touching prescribed faces | 29.57 at t ≈ 0.231 |
| Net outward volume flux per span at t = 1.2 | −0.080882 |
| Nominal inlet volume flux per span | 2.0 |

The outward flux sums the four domain boundaries using MAC face lengths. It was negative at all 49 saved times, ranging from −0.080882 to −0.002429. The final value means inflow exceeded outflow by 4.04% of nominal inlet flow. This is an instantaneous ratio. NumPy and OpenMP reproduced it.

The exterior check excludes two layers of outer cells and every cell touching a reset face. Small exterior residuals can therefore coexist with a substantial global flux defect. The interface maximum alone cannot identify the source of the signed imbalance. The actuator was off.

**Correction to the earlier development summary** — The previously quoted exterior maximum of 3.20 × 10⁻¹⁴ omitted the first step. Both saved cycle logs give 6.04 × 10⁻¹⁴ at t = 0.007324 when all 173 steps are included.

## Finding 2 — Load sensitivity during impulsive startup

At 10° nose up, the stationary test sampled t = 0.04 at Re_c = 100. Positive solver rotation is counterclockwise, so the configured angle was −10°. The common-step run used 40 steps of 0.001 on every mesh.

| Cells per chord | Adaptive Cl | Common-step Cl | Common-step Cd | Common-step upper Cf at x/c = 0.5 |
|---:|---:|---:|---:|---:|
| 32 | 3.585 | 0.821 | 1.254 | 0.496 |
| 48 | 6.743 | 0.853 | 1.646 | 0.665 |
| 64 | 1.874 | 0.860 | 1.843 | 0.753 |

Matching the time step reduced lift scatter. Drag and shear still changed substantially. These brief confined runs do not establish convergence. One hypothesis is that the pressure RHS, div(u*)/Δt, amplifies a residual after a shortened final step. The comparison changes the entire step history, so it cannot isolate that mechanism.

The solver uses finite volumes, SSP-RK3 momentum advancement, a fractional-step projection and direct forcing on solid MAC faces. It imposes velocity before projection, corrects the fields, reapplies outer conditions and resets solid velocities. Surface loads come from integrated stresses. The stored final IBM reaction captures only the final replacement impulse.

Pressure is kinematic. The reporter uses the inlet-column mean as reference and extrapolates from exterior probes at d and 2d, with d twice the largest nearby grid spacing. Relative tangential velocity subtracts the rigid extension. Bilinear stencils touching the solid are rejected. Probe distance therefore changes with the mesh, complicating separation of flow error from extraction error.

## Finding 3 — Control and separation remain exploratory

Disabling the actuator reproduced baseline arrays exactly. The prescribed paired slot had net flux below 10⁻¹⁵ in the tests. Its discrete curl was divergence-free to 10⁻¹³ before masking. Actual delivered wall flux after masking and projection still needs measurement. The paired study covered startup only.

Separation candidates require a downstream positive-to-negative Cf crossing and persistent reversed relative flow. The detector excludes the first and last 5% of chord and requires overlap over at least 0.03c and three consecutive samples in two frames. Synthetic cases passed. The resulting locations are Eulerian indicators sensitive to sampling, thresholds and moving stagnation points.

## Recommended diagnostic sequence for GPT to evaluate

1. **Close the discrete flux budget.** Record signed flux on each outer boundary and the sum of cell divergence times cell area before projection, after correction, after outer boundary updates and after each IBM reset. Compare the sum over all cells with the boundary flux using identical face geometry. Partition it into disjoint outer, IBM-adjacent and remaining cells. For a fluid-only budget also account for changing solid membership and moving-wall flux.
2. **Isolate the responsible operation.** Repeat with identical domain, grid, boundary conditions and time steps for empty flow, a fixed foil, pure heave, pure pitch and combined motion. Keep control off. Check when each signed imbalance first appears and whether it tracks mask changes. Test domain clearance and outlet treatment separately.
3. **Separate step-history and pressure effects.** From the same checkpoint vary only the next Δt. Compare projected pressure, surface loads, pre-projection divergence and post-reset slip. Follow with matched-time refinements and independent probe-offset sweeps. Retain the current regression baseline.
4. **Gate research runs on evidence.** Establish flux and load uncertainty against a refined reference and independent control-volume forces. Compare settled cycles against a matched physical benchmark. Measure delivered slot flux and actuator work before claiming a benefit.

Please rank likely mechanisms, identify the specific measurements that distinguish them, and recommend a minimal regression test for the first proposed fix. Explain how to justify tolerances from conservation identities, pressure-solve accuracy or refinement data. Avoid assuming the pressure solver or IBM is solely responsible.

## Reproduction and evidence

Run from the repository root with the project environment activated.

```bash
python scripts/validate_naca0012.py --quick
python scripts/validate_naca0012.py --quick --backend openmp --threads 4
python scripts/validate_naca0012.py --full
python -m pytest -q tests/test_naca.py -k cycle
python -m pytest -q tests/test_airfoil_backends.py -k mesh_sensitivity
```

Local evidence is under `output/naca0012-validation/`. Generated outputs are ignored by Git. Share these files separately if the reviewer has no workspace access.

| Run directory | Files to inspect |
|---|---|
| `b0c3feb6e6374ab79f2498c5446c7894` | NumPy `cycle.txt`, `cycle_surface/loads.csv`, `cycle_surface/separation.png`, `shear_error.txt` |
| `1410f92dd0b746da8efcfd35f604f7f5` | OpenMP equivalents and `summary.json` |
| `d1502b1396964644a043d8de34fc6b51` | Full `summary.json`, `mesh.txt`, `mesh_fixed_dt.txt` |

Start code review with `src/solver/projection.py`, `src/solver/boundary.py`, `src/solver/ibm.py`, `src/solver/simulation.py`, `analysis/single/naca.py`, `tests/test_naca.py` and `tests/test_airfoil_backends.py`. The implementation guide is `docs/NACA0012.md`.
