# NACA0012 progress

## Phase 0 complete

- src/geometry/shapes.py provides inverse transforms and analytic MAC face masks for polygons, circles, squares and finite-edge NACA profiles centered at midchord. setup.py resolves legacy shapes, viscosity and free DoFs. Add shared closed thickness, pivot and oriented contour. Radius currently sets Re even with explicit chord.
- motion.py and structure.py supply circle oscillation and free rigid velocities. ibm.py refreshes masks, integrates face impulses and free moments, and applies binary stationary or weighted moving targets. Extend for combined prescribed poses. projection.py currently uses step-start IBM during RK and updates at step end. Check stage timing and restart from absolute time.
- analysis/single/aerodynamics.py has vectorized bilinear interpolation, snapshot and cylinder stress/force tools. Add exterior MAC probes, shear and separation specific to the airfoil. Keep cylinder reports separate.
- src/configuration maps schema keys through TOML to legacy CLI. studies/run.py expands parameter products and resumes manifests. Reuse both. src/backends shares projection with OpenMP kernels and SciPy or optional Pardiso pressure solves. hpc/sol_openmp_sim.sbatch sources sol_openmp_env.sh for NS_PYTHON, build, affinity and srun.
- Baseline `python -m pytest -q tests/test_ibm.py tests/test_rk3.py` passed 39. Existing tests also cover configuration, restart, operators, backends, HPC and studies.

Resume on feature/naca0012-flow-control with the command above. On this Windows checkout use `.\.venv\Scripts\python.exe` for python. Remaining phases 1–4 geometry through separation first, then gated 5–7 control and studies, 8–10 regression, validation and documentation. No aerodynamic validation yet.

## Phase 1 complete

Closed contour, pivot, MAC masks, three examples and field plot added. Quick passed 2 including mirror velocity and zero lift impulse within 1e-10 (roundoff allowance for the symmetric solve). IBM tests passed 35. Fixed legacy namespace regression, then configuration and NACA passed 33. Next implement motion and stage timing. Grid and domain convergence remain open.

Resume with `python scripts/validate_naca0012.py --quick`.

## 2 Prescribed motion

Complete. Quick NumPy and OpenMP (4 threads) passed 7 each. Differentiation during and after startup, periodicity, combined no-slip and absolute-time restart agree. Fixed t=.04 transverse IBM force 2.43e-17, max divergence 4.16 including IBM faces. Investigate spatial divergence before research use. Next add exterior stress recovery.

Resume with `python scripts/validate_naca0012.py --quick` after phase 2.

## 3 Surface extraction

Complete. Quick passed 9. Manufactured cubic tangential profile at 32, 64 and 128 cells/chord yielded absolute Cf errors 3.645e-4, 9.459e-5 and 2.242e-5. Linear pressure recovered to floating precision. Max |Cl| 2.0e-15 over the symmetric smoke history. Next detect persistent reversed shear. No claim of physical convergence.

Resume with `python scripts/validate_naca0012.py --quick` after phase 3.

## 4 Separation indicators

Complete. Synthetic crossings, edge filtering, simultaneous bubbles and temporal persistence verified. Milestone full run 8890d35e83ed4d8ab9ca1851e085645e passed 270 with 9 optional skips (long wakes and unavailable MKL). Added cycle and deliberate corruption checks, then quick passed 11. Combined startup + period max exterior divergence 3.20e-14, max CFL 0.3175, peak touching IBM 29.57 including impulsive start. Exterior excludes two boundary layers of cells and cells touching reset faces. The interface defect is significant. Only conservative prescribed actuation is in scope next. No physical validation.

Resume with `python scripts/validate_naca0012.py --quick` after phase 4.

## 5 Balanced transpiration

Complete for balanced pairs. Quick 14 passed. Zero amplitude matched exactly, both sides had <1e-15 net prescribed flux and discrete curl divergence within 1e-13. Added outer flux and L/D. A direct pytest run exposed missing Tk files, switched to noninteractive figures and all 4 targeted tests passed. Delivered flux at the immersed interface still requires refinement. Next provide the channel coupling interface.

Resume with `python scripts/validate_naca0012.py --quick` after phase 5.

## 6 Future Tesla valve coupling

Interface complete. Signed trial rates including zero converted to balanced pairs. Channel and balanced tests passed 3. Actual geometry, pressure feedback and validation deferred pending design. Next extend studies.

Resume with `python scripts/validate_naca0012.py --quick` after phase 6.

## 7 Parametric studies

Complete. Study generation and sweep checks passed 2. Ran the two-case demonstration and --resume in output/naca0012-validation/demo-7. Each case retained one attempt. CSV shows Re_c=100, k=π and St_h=.1. Next verify backend parity, SOL entry and comprehensive regression.

Resume with `python scripts/validate_naca0012.py --quick` after phase 7.

## 8 Verification and numerical limits

Software verification complete where supported. Full regression 2220fb0cc13140aeaf85e4b910b280db passed 279, skipped 10. Four-thread quick passed 17. Added common-step refinement after seeing adaptive load scatter. Backend, mesh and config retest passed 34, skipped one PARDISO. See NACA0012.md for table. Numerical convergence and physical validation remain open. Next finish validation packaging and SOL.

Resume with `python scripts/validate_naca0012.py --quick` after phase 8.

## 9 Validation commands

Completed validation packaging. Full d1502b1396964644a043d8de34fc6b51 passed 281, skipped 10 (8 unavailable oneMKL, 2 opt-in wake tests). Four local SOL script checks passed. After adding whole-cycle reports NumPy b0c3feb6e6374ab79f2498c5446c7894 and four-thread OpenMP 1410f92dd0b746da8efcfd35f604f7f5 each passed 17 with zero skips. Uncontrolled outer flux at t=1.2 was -0.08088. No SOL job was submitted. Next finalize research caveats and reproduction guide.

Resume with `python scripts/validate_naca0012.py --quick` after phase 9.

## 10 Reproduction and open research questions

Documentation complete. Verified main.py and analysis.single.naca using the same --config cases/naca0012/smoke.toml --outdir output/naca0012-validation/cli-check-10. All seven outputs present. Implementation phases 0–10 are committed locally. Open verification includes PARDISO, optional long wakes and a real SOL run. Prioritize mass balance, grid/time convergence, independent validation and channel design before physical interpretation.

### Resume from the repository root

```bash
git status -sb
python scripts/validate_naca0012.py --quick
python scripts/validate_naca0012.py --quick --backend openmp --threads 4
python scripts/validate_naca0012.py --full
python -m studies.run studies/naca0012.toml --outdir output/naca0012-validation/demo-7 --resume
```

Use the full command at milestones. Test a single change with `python -m pytest -q tests/test_naca.py -k cycle`. Source inventory is available with `git diff --name-status main...HEAD`.

Resume with `python scripts/validate_naca0012.py --quick` after phase 10.
