"""Rebuild CSVs and plots from a complete or interrupted study."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

GROUP = ("mode", "method", "backend", "t", "n", "flow", "pressure")


def write(root, name, rows):
    with (root / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def aggregate(reps, count):
    groups = defaultdict(list)
    for r in reps:
        groups[tuple(r[k] for k in GROUP)].append(r)
    summary = []
    for key, samples in groups.items():
        row = dict(zip(GROUP, key))
        if len(samples) != count or any(r["status"] != "ok" for r in samples):
            row.update(status="incomplete")
        else:
            row.update(status="ok", cells_per_thread=row["n"]**2 / row["t"])
            for k in samples[0]:
                if k.endswith("_s") or k == "iterations":
                    values = [s[k] for s in samples if s[k] is not None]
                    if values:
                        row[k] = median(values)
                        if k in ("total_s", "pressure_s"):
                            row["mad_" + k] = median(abs(x-row[k]) for x in values)
            row["max_residual"] = max(s["max_residual"] for s in samples)
            row["peak_mib"] = max((s["peak_mib"] or 0 for s in samples), default=0)
            parts = samples[0]["parts"]
            row["nonpressure_rank"] = ", ".join(sorted(parts, key=row.get, reverse=True))
            if "early_s" in row:
                row["late_over_early"] = row["total_s"] / row["early_s"]
        summary.append(row)
    valid = [r for r in summary if r["status"] == "ok"]
    for r in valid:
        only = r["mode"] == "pressure"
        metric = "pressure_s" if only else "total_s"
        for b in valid:
            if b["t"] != 1:
                continue
            if b["mode"] == r["mode"] and b["method"] == r["method"] and (
                    b["n"] == r["n"] or r["mode"] == "weak"):
                ratio = b[metric] / r[metric]
                if r["mode"] == "weak":
                    r["weak_efficiency"] = ratio
                else:
                    r.update(speedup=ratio, efficiency=ratio/r["t"])
            if (b["mode"] == ("pressure" if only else "serial") and
                    b["method"] == "scipy" and b["n"] == r["n"]):
                r["vs_serial"] = b[metric] / r[metric]
        r["baseline"] = "ok" if ("vs_serial" in r and
            ("speedup" in r or "weak_efficiency" in r)) else "missing"
    return summary


def report(root, plots=True):
    """Read raw attempts from the study root and rebuild derived files separately."""
    start = perf_counter()
    data = json.loads((root / "manifest.json").read_text())
    cfg = data["config"]
    status, accuracy, raw, reps = [], [], [], []
    passed = set()
    for key, job in data["jobs"].items():
        marker = root / (key + ".json")
        record = json.loads(marker.read_text()) if marker.exists() else {"status": "missing"}
        dest = root / record.get("path", "missing")
        result = dest / "result.json"
        info = {k: v for k, v in job.items() if k not in ("against", "serial")}
        n = job["n"]
        info.update(id=key, nx=n, ny=n, cells=n*n, config_hash=data["hash"],
                    study=cfg["study"], acceptance=cfg["accept"], **record)
        if not result.exists() and info["status"] == "ok":
            info.update(status="missing")
        if (dest / "spec.json").exists():
            hw = json.loads((dest / "spec.json").read_text())["hardware"]
            info.update(host=hw["host"], cpu=hw["cpu"], allocated=hw["allocated"])
        status.append(info)
        if job["mode"] == "check":
            if info["status"] == "ok":
                passed.add(key)
            if result.exists():
                r = json.loads(result.read_text())
                for e in r["errors"]:
                    accuracy.append(dict(**info, array_exact=e.pop("exact"), **e,
                        residual=r["residuals"][e["step"]-1], common_residual=r["common_residual"],
                        iterations=r["iterations"][e["step"]-1] if r["iterations"] else None))
            continue
        if info["status"] == "ok" and job["gate"] not in passed:
            info["status"] = "blocked"
        if info["status"] != "ok":
            reps.append(info)
            continue
        r = json.loads(result.read_text())
        r["output_s"] = float((dest / "output_seconds.txt").read_text())
        rows = r.pop("rows")
        measured = [s for s in rows if s["window"] == "measured"]
        expected = range(cfg["warmup"]+1, cfg["warmup"]+cfg["steps"]+1)
        if ([s["step"] for s in measured] != list(expected)
                or any(not s["converged"] or not 0 <= s["residual"] <= 5e-10 for s in rows)):
            info["status"] = "invalid"
        raw.extend({**info, **step} for step in rows)
        if info["status"] != "ok":
            reps.append(info)
            continue
        times = {k: mean(s[k] for s in measured) for k in measured[0] if k.endswith("_s")}
        early = [s["total_s"] for s in rows if s["window"] == "early"]
        if early:
            times["early_s"] = mean(early)
        reps.append(dict(**info, **r, **times, warmup=cfg["warmup"], steps=cfg["steps"],
                         parts=[k for k in times if k not in ("total_s", "pressure_s", "other_s", "early_s")],
                         iterations=mean(s["iterations"] for s in measured) if measured[0]["iterations"] is not None else None,
                         max_residual=max(s["residual"] for s in measured)))
    summary = aggregate(reps, cfg["repeats"])
    for row in summary:
        row.update(study=cfg["study"], config_hash=data["hash"], accept=cfg["accept"],
                   cpu=cfg["cpu"], reps=cfg["repeats"], warmup=cfg["warmup"], steps=cfg["steps"])
    grids = sorted({(j["t"], j["n"]) for j in data["jobs"].values()
                    if j["mode"] in ("weak", "coupled")})
    reports = root / "reports"
    reports.mkdir(exist_ok=True)
    write(reports, "grids", [dict(threads=t, nx=n, ny=n, cells=n*n, cells_per_thread=n*n/t)
                          for t, n in grids])
    for name, rows in (("status", status), ("accuracy", accuracy), ("steps", raw),
                       ("repetitions", reps), ("summary", summary)):
        write(reports, name, rows)
    (reports / "report_seconds.txt").write_text(str(perf_counter()-start))
    if plots:
        draw(reports, cfg, [r for r in summary if r["status"] == "ok"])
    return reports


def draw(root, cfg, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prefix = "Smoke only" if cfg["study"] == "smoke" else cfg["study"]
    prefix += " · " + cfg["accept"]
    for mode in ("pressure", "coupled", "fixed", "weak"):
        group = [r for r in rows if r["mode"] == mode]
        if not group:
            continue
        metrics = [("pressure_s", "Pressure (s)")]
        if mode != "pressure":
            metrics.insert(0, ("total_s", "Step (s)"))
        if mode == "weak":
            metrics.append(("weak_efficiency", "T(1) / T(t)"))
        else:
            metrics.extend([("speedup", "Speedup vs own t=1"), ("efficiency", "Speedup / t"),
                            ("vs_serial", "Speedup vs NumPy/SciPy")])
        fig, axes = plt.subplots(len(metrics), 1, figsize=(9, 2.65*len(metrics)), sharex=True,
                                 layout="constrained")
        for ax, (key, label) in zip(axes, metrics):
            for m in sorted({r["method"] for r in group}):
                series = sorted([r for r in group if r["method"] == m], key=lambda r: r["t"])
                ax.errorbar([r["t"] for r in series], [r.get(key, float("nan")) for r in series],
                            yerr=[r.get("mad_"+key, 0) for r in series], marker="o",
                            label=m + (" (p=1)" if all(r["pressure"] == 1 for r in series) else " (p=t)"))
            ax.set_xscale("log", base=2)
            ax.set_ylabel(label)
            ax.grid(alpha=.25)
        axes[0].legend(ncol=3, fontsize=8)
        ticks = sorted({r["t"]: r["n"] for r in group}.items())
        axes[-1].set_xticks([t for t,n in ticks], [f"{t}\n{n}²" for t,n in ticks])
        axes[-1].set_xlabel("Threads t / grid")
        flow = {"fixed": "flow=1", "pressure": "fixed RHS", "weak": "flow=t", "coupled": "flow=t"}[mode]
        fig.suptitle(f"{prefix} · {mode} · {flow} · median of means ± MAD for times")
        fig.savefig(root / (mode+".png"), dpi=150)
        plt.close(fig)
    for mode in ("coupled", "weak", "fixed"):
        subset = [r for r in rows if r["mode"] in ("serial", mode)]
        if not any(r["mode"] == mode for r in subset):
            continue
        fig, ax = plt.subplots(figsize=(11, 2+.34*len(subset)), layout="constrained")
        keys = ("pressure_s", "rhs_s", "convection_diffusion_s", "rk_s", "fused_momentum_s",
                "ibm_force_s", "boundary_s", "correction_s", "dt_s", "other_s")
        labels = [f"{r['backend']} {r['method']} {r['n']}² {r['flow']}/{r['pressure']}" for r in subset]
        left = [0]*len(labels)
        for k in keys:
            widths = [r.get(k, 0) for r in subset]
            ax.barh(labels, widths, left=left, label=k[:-2])
            left = [a+b for a,b in zip(left, widths)]
        ax.set_title(f"{prefix} · {mode} · grid and flow/pressure threads")
        ax.set_xlabel("Median component means (s)")
        ax.legend(loc="upper left", bbox_to_anchor=(1,1))
        fig.savefig(root / (mode+"-breakdown.png"), dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
