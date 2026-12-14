"""Compare lambda=20 outlets and normalize spacing powers by a measured single cylinder."""

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path(__file__).resolve().parent
SUITE = SOURCE.parents[1] / "results/tandem_cylinders"
sys.path.insert(0, str(SUITE.parents[1]))
sys.path.insert(0, str(SOURCE))
from src.configuration.legacy import ConfigParser
from case_paths import case_output_dir, case_results_dir, spacing_cases


def window(t, values, start, end):
    """Trim to an exact shared interval, interpolating only its boundary samples."""
    t, values = np.asarray(t), np.asarray(values)
    if (len(t) < 2 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)
            or not np.all(np.isfinite(values))):
        raise ValueError("History must have finite samples and strictly increasing times")
    if not t[0] <= start < end <= t[-1]:
        raise ValueError(f"Requested [{start:g},{end:g}] outside saved [{t[0]:g},{t[-1]:g}]")
    selected = (t > start) & (t < end)
    return (np.r_[start, t[selected], end],
            np.r_[np.interp(start, t, values), values[selected], np.interp(end, t, values)])


def mean_over(t, values, start, end):
    ts, ys = window(t, values, start, end)
    return float(np.sum(0.5 * (ys[1:] + ys[:-1]) * np.diff(ts)) / (end - start))


def normalized_means(run, single_mean, start, end):
    if not np.isfinite(single_mean) or single_mean <= 1e-14:
        raise ValueError("Single-cylinder mean power is zero or too small to normalize")
    return [mean_over(run["t"], run[key], start, end) / single_mean
            for key in ("upstream", "downstream", "total")]


def load_run(config_folder, run_folder, *, histories_only=False):
    """Require a complete motion history and matching saved domain/grid metadata."""
    managed = (run_folder / "input.toml").is_file()
    config = ConfigParser(str(run_folder / "input.toml" if managed else config_folder / "config.txt"))
    output = run_folder if managed else run_folder / "simulation"
    results = run_folder if managed else case_results_dir(run_folder.parents[1], run_folder.name)
    target = config.get("t_end", dtype=float)
    domain_keys = ("nx", "ny", "x_min", "x_max", "y_min", "y_max")
    if histories_only:
        report = (results / "aero_report.txt").read_text(encoding="utf8")
        saved = [line.split(":", 1)[1] for line in report.splitlines()
                 if line.startswith("Y damping (c)") and ":" in line]
        if len(saved) != 1:
            raise ValueError(f"{run_folder.name}: missing or ambiguous saved damping")
        damping = float(saved[0])
        tandem = (results / "tandem_y_velocity_squared.csv").is_file()
        experiment = ConfigParser(str(config_folder / "experimental_config.txt"))
        if experiment.get("cylinder_downstream", False, bool) != tandem:
            raise ValueError(f"{run_folder.name}: monitor and configured body count differ")
    else:
        snapshots = sorted(output.glob("snap_*.npz"))
        if not snapshots:
            raise ValueError(f"{run_folder.name}: no snapshots; use --histories-only for archived reports")
        with np.load(snapshots[-1], allow_pickle=False) as snapshot:
            if float(snapshot["t"]) < target - 1e-8:
                raise ValueError(f"{run_folder.name}: simulation has not reached t={target:g}")
            tandem = bool(snapshot["meta_cylinder_downstream_enabled"])
            damping = float(snapshot["meta_cylinder_free_y_damping"])
            for key in domain_keys:
                if not np.isclose(float(snapshot[f"meta_{key}"]), config.get(key, dtype=float)):
                    raise ValueError(f"{run_folder.name}: saved {key} does not match its current config")
    with np.load(results / "nonuniform_grid.npz", allow_pickle=False) as grid:
        if histories_only:
            for key in domain_keys:
                if not np.isclose(float(grid[key]), config.get(key, dtype=float)):
                    raise ValueError(f"{run_folder.name}: saved {key} does not match its current config")
        for key in ("uniform_x_start", "uniform_x_end", "uniform_y_start", "uniform_y_end"):
            if not np.isclose(float(grid[key]), config.get("grid_" + key, dtype=float)):
                raise ValueError(f"{run_folder.name}: saved concentration region differs from config")
    monitor = "tandem_y_velocity_squared.csv" if tandem else "y_velocity_squared.csv"
    data = np.atleast_1d(np.genfromtxt(results / monitor, delimiter=",", names=True))
    t = data["t"]
    if len(t) < 2 or t[0] > 1e-8 or t[-1] < target - 1e-8:
        raise ValueError(f"{run_folder.name}: incomplete motion history")
    if not np.isfinite(damping) or damping < 0:
        raise ValueError("Invalid saved damping coefficient")
    front = damping * data["primary_velocity_y_squared" if tandem else "velocity_y_squared"]
    rear = damping * data["downstream_velocity_y_squared"] if tandem else np.zeros_like(front)
    if np.any(front < 0) or np.any(rear < 0):
        raise ValueError("Velocity squared cannot be negative")
    total = front + rear
    if tandem and not np.allclose(total, damping * data["total_velocity_y_squared"]):
        raise ValueError("Saved tandem sum is inconsistent with individual velocities")
    # Also checks finite power values and monotonic time before using the data.
    window(t, total, float(t[0]), float(t[-1]))
    return dict(t=t, upstream=front, downstream=rear, total=total,
                target=target, results_dir=results / "reports" if managed else results)


def compare_domains(reference, extended, start, end, destination, *, coeff_t_min=None):
    coefficients = []
    for run in (reference, extended):
        data = np.atleast_1d(np.genfromtxt(run["results_dir"] / "aero.csv",
                                         delimiter=",", names=True))
        window(data["t"], data["c_l"], float(data["t"][0]), float(data["t"][-1]))
        coefficients.append(data)
    # The aerodynamic pipeline drops the final endpoint; compare the overlap.
    coeff_start = max(start if coeff_t_min is None else coeff_t_min,
                      *(float(data["t"][0]) for data in coefficients))
    coeff_end = min(end, *(float(data["t"][-1]) for data in coefficients))
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
    metrics = []
    for run, data, label in zip((reference, extended), coefficients, ("Outlet x=50", "Outlet x=100")):
        values = {
            "mean_CD_upstream": mean_over(data["t"], data["c_d"], coeff_start, coeff_end),
            "mean_CL_upstream": mean_over(data["t"], data["c_l"], coeff_start, coeff_end),
        }
        cl_t, cl = window(data["t"], data["c_l"], coeff_start, coeff_end)
        values["RMS_CL_upstream"] = np.sqrt(mean_over(cl_t, cl ** 2, coeff_start, coeff_end))
        for key in ("upstream", "downstream", "total"):
            values[f"mean_power_{key}"] = mean_over(run["t"], run[key], start, end)
        metrics.append(values)
        for ax, column in zip(axes[:2], ("c_l", "c_d")):
            ts, ys = window(data["t"], data[column], coeff_start, coeff_end)
            ax.plot(ts, ys, label=label, linewidth=1)
        ts, ys = window(run["t"], run["total"], start, end)
        axes[2].plot(ts, ys, label=label, linewidth=1)
    for ax, ylabel in zip(axes, ("Upstream CL", "Upstream CD", "Total damper power")):
        ax.set(xlabel="Simulation time", ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Lambda=20: outlet-domain comparison")
    fig.savefig(destination / "spacing_20D_outlet_50_vs_100.png", dpi=180)
    plt.close(fig)
    with (destination / "spacing_20D_outlet_50_vs_100.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "outlet_x50", "outlet_x100", "difference",
                         "relative_difference_percent", "t_start", "t_end"])
        for key, old in metrics[0].items():
            new = metrics[1][key]
            percent = 100 * (new - old) / abs(old) if abs(old) > 1e-14 else float("nan")
            bounds = (start, end) if "power" in key else (coeff_start, coeff_end)
            writer.writerow([key, old, new, new - old, percent, *bounds])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t-min", type=float,
                        help="Override the shared start time from the power post config")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--histories-only", action="store_true",
                           help="Use archived reports, grids and velocity histories without snapshots")
    selection.add_argument("--study", type=Path, help="Directory produced by studies/spacing.toml")
    parser.add_argument("--outdir", type=Path, help="Destination for the comparison reports")
    args = parser.parse_args()
    post_config = SUITE / "configs" / "post_config.txt"
    folders = {}
    if args.study:
        manifest = json.loads((args.study / "manifest.json").read_text(encoding="utf8"))
        for run in manifest["runs"]:
            name = run["case"].split("/")[-1]
            if run["status"] == "complete":
                if name in folders:
                    parser.error(f"multiple runs for {name}, expected a single spacing campaign")
                folders[name] = args.study / run["id"]
        required = {"spacing_20D", "single_cylinder_outlet_50", "tandem_spacing_20D_outlet_100"}
        missing = required.difference(folders)
        if missing:
            parser.error("missing completed control cases: " + ", ".join(sorted(missing)))
        post_config = folders["spacing_20D"] / "input.toml"
    start = args.t_min
    if start is None:
        start = (ConfigParser(str(post_config)).get("auto_harvested_power_t_min", 0.0, float)
                 if post_config.exists() else 0.0)
    if not np.isfinite(start):
        parser.error("harvested-power start time must be finite")
    def load_case(name):
        work = folders[name] if args.study else case_output_dir(SUITE, name)
        return load_run(SUITE / "configs" / name, work, histories_only=args.histories_only)

    single = load_case("single_cylinder_outlet_50")
    extended = load_case("tandem_spacing_20D_outlet_100")
    reference = load_case("spacing_20D")
    end = min(single["target"], extended["target"], reference["target"])
    if start >= end:
        raise ValueError(f"Need a shared motion history after t={start:g}; runs end at t={end:g}")
    baseline = mean_over(single["t"], single["total"], start, end)
    normalized_means(reference, baseline, start, end)
    if args.histories_only:
        destination = args.outdir or SOURCE.parents[1] / "output/studies/tandem-archive/comparisons"
    else:
        destination = args.outdir or (args.study or SUITE) / "comparisons"
    destination.mkdir(parents=True, exist_ok=True)
    compare_domains(reference, extended, start, end, destination,
                    coeff_t_min=0.0 if args.t_min is None else args.t_min)
    rows = []
    cases = (sorted(Path(name) for name in folders if name.startswith("spacing_"))
             if args.study else spacing_cases(SUITE))
    for case in cases:
        try:
            run = load_case(case.name)
            ratios = normalized_means(run, baseline, start, end)
        except (OSError, ValueError, KeyError) as exc:
            print(f"{case.name}: skipped ({exc})", flush=True)
            continue
        rows.append([float(case.name[8:-1]), *ratios, baseline, start, end])
        ts, ys = window(run["t"], run["total"], start, end)
        np.savetxt(destination / f"{case.name}_normalized_power.csv",
                   np.column_stack((ts, ys / baseline)), delimiter=",",
                   header="t,total_power_over_single_mean_power", comments="")
    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    for index, label in enumerate(("Upstream", "Downstream", "Total"), start=1):
        ax.plot([row[0] for row in rows], [row[index] for row in rows], "o-", label=label)
    ax.axhline(1, color="gray", linestyle="--", label="Single-cylinder reference")
    ax.set(xlabel=r"Center spacing $\lambda=L/D$",
           ylabel=r"$\overline{P}/\overline{P}_{single}$",
           title=f"Power normalized by measured single-cylinder mean (t={start:g}–{end:g})")
    ax.set_xticks([row[0] for row in rows])
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(destination / "normalized_power_vs_spacing.png", dpi=180)
    plt.close(fig)
    with (destination / "normalized_power_vs_spacing.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lambda_L_over_D", "upstream_over_single", "downstream_over_single",
                         "total_over_single", "single_mean_power", "t_start", "t_end"])
        writer.writerows(rows)
    ts, power = window(single["t"], single["total"], start, end)
    np.savetxt(destination / "single_cylinder_power.csv", np.column_stack((ts, power)),
               delimiter=",", header="t,power", comments="")
    (destination / "README.txt").write_text(
        f"Measured single-cylinder mean power: {baseline:.12g}\n"
        f"Shared power interval: [{start:g}, {end:g}].\n"
        "P=c*y_dot^2; numerator and denominator use time-weighted means.\n"
        "Total ratio is (P_upstream+P_downstream)/P_single; no factor of two.\n"
        "CL/CD are upstream-cylinder surface-force coefficients; power includes both cylinders.\n"
        "CL/CD comparison uses the overlap of saved aerodynamic histories.\n"
        "Local X spacing is matched in the lambda=20 dense region; stretched outlet cells differ.\n"
        "A small difference supports outlet independence for these metrics; this is not a grid-convergence study.\n",
        encoding="utf-8")
    print(f"Single-cylinder mean power = {baseline:.9g}; saved comparisons to {destination}")


if __name__ == "__main__":
    main()
