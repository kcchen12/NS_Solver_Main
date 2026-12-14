"""Plot mechanical damper power P=c*y_dot**2 for the spacing sweep."""

from pathlib import Path
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SOURCE = Path(__file__).resolve().parent
SUITE = SOURCE.parents[1] / "results/tandem_cylinders"
sys.path.insert(0, str(SUITE.parents[1]))
from src.configuration.legacy import ConfigParser
from compare_results import load_run, mean_over, window
from case_paths import case_output_dir, case_results_dir, spacing_cases


def draw(ax, t, primary, downstream, total, spacing):
    mean = np.trapezoid(total, t) / (t[-1] - t[0])
    ax.plot(t, primary, label="Upstream", color="#2878b5", linewidth=1.1)
    ax.plot(t, downstream, label="Downstream", color="#e07b27", linewidth=1.1)
    ax.plot(t, total, label="Total", color="#238b57", linewidth=1.3)
    ax.axhline(mean, color="#555555", linestyle="--", linewidth=1,
               label=f"Mean total = {mean:.4g}")
    ax.set(title=f"{spacing} center spacing", xlabel="Simulation time",
           ylabel=r"Mechanical damper power $P=c\dot{y}^{2}$ (solver units)")
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))
    ax.grid(alpha=0.22)
    ax.legend(fontsize=8, loc="upper left")


def main():
    t_min = ConfigParser(str(SUITE / "configs" / "post_config.txt")).get(
        "auto_harvested_power_t_min", 0.0, float)
    if not np.isfinite(t_min):
        raise ValueError("Harvested-power start time must be finite")
    summary_dir = SUITE / "analysis"
    summary_dir.mkdir(parents=True, exist_ok=True)
    available = []
    for case in spacing_cases(SUITE):
        output = case_output_dir(SUITE, case.name) / "simulation"
        snapshots = sorted(output.glob("snap_*.npz"))
        monitor = case_results_dir(SUITE, case.name) / "tandem_y_velocity_squared.csv"
        if monitor.exists() and snapshots:
            data = np.atleast_1d(np.genfromtxt(
                monitor, delimiter=",", names=True))
            target = ConfigParser(str(case / "config.txt")).get("t_end", dtype=float)
            with np.load(snapshots[-1], allow_pickle=False) as snapshot:
                snapshot_time = float(snapshot["t"])
            if (len(data) >= 2 and np.isfinite(data["t"][-1])
                    and data["t"][-1] >= target - 1e-8
                    and snapshot_time >= target - 1e-8):
                if data["t"][-1] > t_min:
                    available.append((case, data, snapshots[-1]))
                else:
                    print(f"{case.name}: skipped (need motion history after t={t_min:g})")
            else:
                print(f"{case.name}: skipped (run has not reached t={target:g})")
        else:
            print(f"{case.name}: skipped (no saved motion history or snapshots)")
    if not available:
        raise ValueError(f"No completed spacing cases have saved motion history after t={t_min:g}")
    rows = (len(available) + 1) // 2
    overview, axes = plt.subplots(rows, 2, figsize=(14, 4.5 * rows),
                                  constrained_layout=True, squeeze=False)
    summary = []
    for ax, (case, data, latest) in zip(axes.flat, available):
        name = case.name
        spacing = name.removeprefix("spacing_")
        t = data["t"]
        if len(t) < 2 or not np.all(np.isfinite(t)) or not np.all(np.diff(t) > 0):
            raise ValueError(f"{name}: invalid or insufficient time samples")
        # Prefer the damping actually saved by the simulation over an editable config.
        with np.load(latest, allow_pickle=False) as snapshot:
            if "meta_cylinder_free_y_damping" in snapshot:
                damping = float(snapshot["meta_cylinder_free_y_damping"])
            else:
                damping = ConfigParser(str(case / "experimental_config.txt")).get(
                    "cylinder_free_y_damping", dtype=float)
        primary = damping * data["primary_velocity_y_squared"]
        downstream = damping * data["downstream_velocity_y_squared"]
        total = primary + downstream
        if not np.all(np.isfinite(total)) or np.any(total < 0):
            raise ValueError(f"{name}: invalid power samples")
        if not np.allclose(total, damping * data["total_velocity_y_squared"]):
            raise ValueError(f"{name}: total power is inconsistent")
        start, end = max(t_min, t[0]), t[-1]
        _, downstream = window(t, downstream, start, end)
        t, primary = window(t, primary, start, end)
        total = primary + downstream
        destination = case_results_dir(SUITE, name)
        destination.mkdir(parents=True, exist_ok=True)
        np.savetxt(destination / "harvested_power.csv",
                   np.column_stack((t, primary, downstream, total)), delimiter=",",
                   header="t,upstream_power,downstream_power,total_power", comments="")
        fig, single_ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
        draw(single_ax, t, primary, downstream, total, spacing)
        fig.suptitle(f"Harvested mechanical power | damping c={damping:g}")
        fig.savefig(destination / "harvested_power.png", dpi=180)
        plt.close(fig)
        draw(ax, t, primary, downstream, total, spacing)
        means = [np.trapezoid(p, t) / (t[-1] - t[0])
                 for p in (primary, downstream, total)]
        summary.append([spacing, damping, t[0], t[-1], *means])
        print(f"{name}: t={t[-1]:g}, c={damping:g}, mean total={means[-1]:.6g}")
    for ax in list(axes.flat)[len(available):]:
        ax.set_visible(False)
    overview.suptitle("Harvested mechanical power | spacing sweep | independent vertical scales")
    overview.savefig(summary_dir / "power_histories_all_spacings.png", dpi=180)
    plt.close(overview)
    with (summary_dir / "mean_mechanical_power.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["center_spacing", "damping", "t_start", "t_end",
                         "mean_upstream_power", "mean_downstream_power", "mean_total_power"])
        writer.writerows(summary)

    # The main spacing comparison is dimensionless, using the measured isolated
    # cylinder over the SAME interval as each tandem mean. Never substitute a
    # guessed denominator or silently switch this graph back to solver units.
    baseline_name = "single_cylinder_outlet_50"
    baseline = load_run(SUITE / "configs" / baseline_name, case_output_dir(SUITE, baseline_name))
    spacings = [float(row[0].removesuffix("D")) for row in summary]
    total_means = [row[-1] for row in summary]
    single_means = [mean_over(baseline["t"], baseline["total"], row[2], row[3])
                    for row in summary]
    if any(not np.isfinite(value) or value <= 1e-14 for value in single_means):
        raise ValueError("Measured single-cylinder mean power is too small to normalize")
    normalized_totals = [total / single for total, single in zip(total_means, single_means)]
    fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
    ax.plot(spacings, normalized_totals, "o-", color="#238b57", linewidth=1.8,
            markersize=7, label="Tandem total / single-cylinder power")
    ax.axhline(1, color="gray", linestyle="--", label="Single-cylinder reference")
    ax.set(xlabel=r"Dimensionless center spacing $\lambda = L/D$",
           ylabel=r"Normalized total power $\overline{P}_{\mathrm{total}}/\overline{P}_{\mathrm{single}}$",
           title="Normalized total harvested mechanical power vs. cylinder spacing")
    ax.set_xticks(spacings)
    ax.set_ylim(bottom=0)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.text(0.5, -0.025,
             "Both cylinders combined / one isolated cylinder over matched averaging intervals.",
             ha="center", fontsize=9)
    comparison_path = summary_dir / "normalized_total_power_vs_spacing.png"
    fig.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    with (summary_dir / "normalized_total_power_vs_spacing.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["lambda_L_over_D", "total_over_single", "mean_total_power",
                         "single_mean_power", "t_start", "t_end"])
        writer.writerows((spacing, ratio, row[-1], single, row[2], row[3])
                         for spacing, ratio, single, row in
                         zip(spacings, normalized_totals, single_means, summary))
    print(f"Saved spacing comparison to {comparison_path}")


if __name__ == "__main__":
    main()
