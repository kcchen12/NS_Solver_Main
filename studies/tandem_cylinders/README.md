# Tandem-cylinder studies

For fresh runs use `python -m studies.run studies/spacing.toml` and the [study guide](../../docs/CONFIGURATION.md).
The campaign launchers here operate on the historical `results/tandem_cylinders/` workspace. They require its local TXT inputs. With only archived reports, grids and velocity histories available, run `python studies/tandem_cylinders/compare_results.py --histories-only` to regenerate the tables in a separate output folder.

```text
results/tandem_cylinders/
  configs/
    post_config.txt                  shared post-processing settings
    <case>/                          config.txt and experimental_config.txt
  output/
    <case>/
      simulation/                    saved simulation snapshots
      run.log                        simulation log
      check.log                      batch validation log
  results/<case>/                    grid metadata, velocity histories, reports, and plots
  analysis/                          spacing-sweep power graphs and tables
  comparisons/                       normalized power and outlet comparisons
studies/tandem_cylinders/
  run.ps1 / run.py                    run or validate the study
  plot_power.py                      regenerate spacing-sweep power graphs
  compare_results.py                 regenerate baseline and outlet comparisons
  regenerate_drag_plots.ps1          regenerate drag and lift plots from saved CSVs
```

| Config directory | Purpose | X bounds | Grid |
| --- | --- | --- | --- |
| `spacing_02D` through `spacing_20D` | Tandem spacings of 2, 3, 5, 7, 9, 11, 14, 17, and 20 diameters | [-10, 50] | 384 × 512 |
| `single_cylinder_outlet_50` | Measure isolated-cylinder damper power on the spacing-20D mesh | [-10, 50] | 384 × 512 |
| `tandem_spacing_20D_outlet_100` | Compare the 20D spacing with the outlet farther downstream | [-10, 100] | 618 × 512 |

All cases use Re=100, D=1, U=1, y=[-20, 20], a dense Y region of [-4, 4],
t_end=200, and save_dt=0.1. Each cylinder moves independently in Y with
displacement and speed limits off. In the spacing sweep the dense X region
starts at -2 and ends 20 units past the rear cylinder. The local X resolution
varies with spacing. The isolated and extended-outlet cases use the 20D dense
region [-2, 40]. The extended outlet preserves the local dx=0.141414D there.

## Run or validate cases

Run these commands from the repository root. The default run resumes each case
from its latest snapshot and refreshes the power plots and comparisons after the
batch succeeds. If the histories are present but restart snapshots are offline, use the isolated TOML runner to start a new campaign.

```powershell
.\studies\tandem_cylinders\run.ps1
.\studies\tandem_cylinders\run.ps1 -Check
.\studies\tandem_cylinders\run.ps1 -Case spacing_07D -Check
```

`-Jobs` controls concurrency and defaults to five. `-SpacingOnly` selects the
nine spacing cases and `-OriginalCases` selects 2D, 3D, 5D, and 7D. `-Case`
accepts any case name from `configs/`. `-Overwrite` starts selected cases from
t=0 by clearing their snapshots and per-case results. `-Check` validates inputs
without running the solver and refreshes the grid previews for the isolated and
extended-outlet cases.

## Regenerate plots from saved data

```powershell
.\.venv\Scripts\python.exe .\studies\tandem_cylinders\plot_power.py
.\.venv\Scripts\python.exe .\studies\tandem_cylinders\compare_results.py
.\studies\tandem_cylinders\regenerate_drag_plots.ps1
```

- `analysis/normalized_total_power_vs_spacing.png` shows total tandem
  power divided by the measured power of one isolated cylinder.
- `analysis/power_histories_all_spacings.png` shows individual and total
  mechanical power histories in solver units.
- `comparisons/normalized_power_vs_spacing.png` shows separate upstream,
  downstream, and total power ratios.
- `comparisons/spacing_20D_outlet_50_vs_100.png` and its CSV compare
  upstream CL and CD and total damper power for the two outlet domains.
- `results/<case>/` contains aerodynamic histories, reports, plots, prepared grid
  metadata, and every-step velocity histories for an individual case.

Power is c*y_dot^2 using the saved damping. Power ratios use time-weighted means
over matched intervals, typically t=140–200. Set the default start in
`configs/post_config.txt` or pass `--t-min` to `compare_results.py`.
