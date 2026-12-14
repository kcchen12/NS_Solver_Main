# Re=100 640x1280 Restart Campaign

The launchers use the four TOML inputs in cases/furi.

1. `00_stationary_spinup_t0_t100`: stationary cylinder from `t=0` to `t=101`
2. `01_stationary_from_t100_t225`: stationary cylinder resumed from the spin-up
3. `02_y_oscillation_from_t100_t225`: free transverse cylinder DoF resumed from the spin-up
4. `03_rotation_from_t100_t225`: free angular/theta cylinder DoF resumed from the spin-up

All cases use the same `640 x 1280` grid and `Re_D = 100` with `D = 1`.

## Timing

For a stationary cylinder near `Re=100`, the expected Strouhal number is roughly
`St ~= 0.16`, so the shedding period is approximately:

```text
T_shed ~= D / (St * U) = 1 / 0.16 = 6.25
```

The production cases run from `t=100.9001` to `t=225`, or about 20 shedding periods
after the shared established stationary state. They use `save_dt = 0.1`, which
is about 62 binary `.npz` snapshots per shedding period.

If your measured shedding period differs, edit `t_end` and/or `save_dt` in the
three production config files.

## Run Order

Run from the repository root.

```powershell
.\studies\furi\run_00_spinup.ps1
.\studies\furi\run_01_stationary.ps1
.\studies\furi\run_02_y_oscillation.ps1
.\studies\furi\run_03_rotation.ps1
```

Or run everything sequentially:

```powershell
.\studies\furi\run_all.ps1
```

The three production cases all resume from:

```text
results/cases_for_furi/output/00_stationary_spinup_t0_t100/snap_100.9001.npz
```

## Motion and analysis

The three continuations request the saved state at t=100.9001. Check the actual snapshot filename when creating a new spin-up. The case filenames retain the historical t100 label. Free Y and theta settings are in the primary body's structure table, with prescribed translation and rotation stationary. These scripts use the historical output paths.

Run `python studies/furi/rerun_aero_t165.py` to analyze existing coefficient histories with a four-segment Hann spectrum from t=165. Results go to `output/studies/furi/analysis_t165_hann4/`.
