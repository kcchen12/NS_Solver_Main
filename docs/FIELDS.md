# Input field guide

These field names are shared by the legacy TXT files and TOML. The headings below follow the three original scopes. See [TOML tables and precedence](CONFIGURATION.md) for how the keys are grouped. Report filenames here are relative to a new run directory.

## Run settings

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

## Experimental settings

- `enable_experimental_config`: master switch; when `false`, all other options in `experimental_config.txt` are ignored
- `truncate_y_cells`: drop this many cells from both the bottom and top y boundaries before running
- `cylinder_experiment`: body shape selector, one of `circle`, `top-indent`, `square`, `airfoil`, or `polygon`
- `cylinder_downstream`: add an optional circular cylinder downstream along +x; defaults to `false`. When `cylinder_free_y_dof = true`, both cylinders oscillate independently in Y with the same Y oscillator settings, each driven by its own IBM force. Otherwise the rear cylinder stays fixed. Motion is independent of power-monitoring options.
- `cylinder_downstream_spacing_ratio`: center-to-center spacing `L/D`, default `3.0`, where `D` is the original cylinder diameter; must be finite and greater than `1`
- `cylinder_downstream_monitor_velocity_squared`: with tandem cylinders and free Y motion enabled, write `outdir/tandem_y_velocity_squared.csv` every step and save `outdir/tandem_y_velocity_squared.png` at completion. Records each cylinder's velocity, velocity squared, and the sum of the two squared velocities. Defaults to `false`. For the shared damping coefficient `c`, total damper power is `c * (velocity_y_primary**2 + velocity_y_downstream**2)`. The primary-only monitor can be enabled simultaneously. Restarts in place keep samples before the checkpoint.
- `polygon_points`, `polygon_angle_deg`: custom body-local vertices and initial orientation when `cylinder_experiment = polygon`
- `cylinder_free_x_dof`, `cylinder_free_y_dof`, `cylinder_free_theta_dof`: enable streamwise, transverse, and/or angular spring-mass-damper motion for the selected bluff body
- `cylinder_free_x_mass`, `cylinder_free_y_mass`, `cylinder_free_x_damping`, `cylinder_free_y_damping`, `cylinder_free_x_stiffness`, `cylinder_free_y_stiffness`: spring-mass-damper parameters for the free body
- `cylinder_free_x_initial_velocity`, `cylinder_free_y_initial_velocity`: initial streamwise/transverse cylinder velocity
- `cylinder_free_y_monitor_velocity_squared`: when `true` with free Y motion, stream time, Y velocity, and Y velocity squared to `outdir/y_velocity_squared.csv` at the initial state and every solver step; include Y velocity squared in verbose diagnostics and save `outdir/y_velocity_squared.png` at completion. Defaults to `false`; enabled in the free-Y case config. The CSV is flushed every step for monitoring during a run. A restart in place retains the pre-checkpoint history and replaces the later continuation. This option works independently of post-processing plot settings. Velocity squared is a mechanical power proxy; constant damper power is `cylinder_free_y_damping * velocity_y_squared`.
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

## Post-processing settings

- `plot`: save the standard end-of-run result figure
- `auto_generate_grid_spacing`: automatically generate `reports/grid.png`
- `auto_generate_coeff_history`: automatically generate `reports/coeff_history.png`
- `auto_include_harvested_power` adds energy and mean and peak damper power to the report. `auto_harvested_power_t_min` sets the absolute start of the power integration window.
- `auto_generate_aero_report`: automatically generate `reports/aero_report.txt`
- `auto_generate_shedding_spectrum`: automatically generate `reports/shedding_spectrum.png`
- `auto_generate_y_oscillation_strouhal`: automatically generate `reports/y_oscillation_strouhal.png`
- `auto_generate_drag_decomposition`: automatically generate `reports/drag_decomposition.csv`
- `auto_generate_drag_decomposition_plot`: automatically generate `reports/drag_decomposition.png`
- `auto_generate_pressure_coefficient_theta`: automatically generate `reports/pressure_coefficient_theta.csv` and `reports/pressure_coefficient_theta.png`
- `auto_generate_time_averaged_fields`: automatically generate `reports/time_averaged_fields.npz`
- `auto_generate_time_averaged_plots`: automatically generate `reports/time_averaged_fields.png`
- `auto_generate_restart_interpolation`: automatically interpolate the latest snapshot onto a finer restart grid
- `restart_interpolation_method`: `linear` or `cubic`
- `restart_interpolation_nx`, `restart_interpolation_ny`: target restart-grid cell counts; `0` defaults to twice the runtime resolution
- `restart_interpolation_outdir`, `restart_interpolation_filename`: where to save the interpolated restart snapshot
- `restart_interpolation_write_grid`: write matching prepared-grid metadata beside the restart snapshot
- `auto_generate_ibm_forcing`: automatically generate `reports/ibm_forcing.png` from the latest snapshot
- `auto_generate_vorticity_video`: automatically generate `reports/vorticity.gif` from all saved snapshots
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

With `inflow_u = 1.0` and `initial_v_perturbation_percent = 2.0`, the solver applies this one-time interior perturbation.

```text
dv = 0.02 * inflow_u = 0.02
```

The perturbation seeds the initial interior field.

### Nonuniform Grid

The current nonuniform grid uses a uniform central core with tanh-stretched outer regions.

- `grid_beta_x` and `grid_beta_y` control how strongly the outer regions stretch away from the core
- `grid_uniform_x_start` and `grid_uniform_x_end` define the flat-spacing core in `x`
- `grid_uniform_y_start` and `grid_uniform_y_end` define the flat-spacing core in `y`
- When the `y` domain is symmetric about `0`, the nonuniform `y` core must also be symmetric

Prepared grid metadata is saved automatically into `outdir` as either:

- `uniform_grid.npz`
- `nonuniform_grid.npz`
