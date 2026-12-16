"""Candidate Eulerian reversals. All coordinates increase from nose to tail."""
import csv
import numpy as np


def candidates(x, cf, velocity, previous, *, edge=.05, width=.03):
    """Return (separation, optional reattachment) for persistent bubbles."""
    x, cf, velocity, previous = map(np.asarray, (x, cf, velocity, previous))
    if not np.isfinite([x, cf, velocity]).all() or not np.all(np.diff(x) > 0):
        raise ValueError("need finite, ordered surface samples")
    valid = (x > edge) & (x < 1-edge)
    indices = np.flatnonzero(valid & (cf != 0))

    def crossing(i, j):
        if j-i > 1:
            return .5*(x[i+1]+x[j-1])
        return x[i]-cf[i]*(x[j]-x[i])/(cf[j]-cf[i])

    events = []
    start = None
    for k, i in enumerate(indices):
        if cf[i] < 0 and k and cf[indices[k-1]] > 0:
            start = k
        if start is None or (cf[i] < 0 and k < len(indices)-1):
            continue
        stop = k if cf[i] > 0 else k+1
        run = indices[start:stop]
        overlap = (velocity[run] < 0) & previous[run]
        spans = np.split(run[overlap], np.flatnonzero(np.diff(run[overlap]) > 1)+1)
        if any(len(s) >= 3 and x[s[-1]]-x[s[0]] >= width for s in spans):
            left = crossing(indices[start-1], run[0])
            right = crossing(run[-1], i) if cf[i] > 0 else None
            events.append((left, right))
        start = None
    return events


def separation_report(history, frames, destination):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(16, 7), layout="constrained")
    axes = fig.subplots(2, 4)
    with (destination/"separation.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["time", "phase", "side", "separation_x_c", "reattachment_x_c"])
        for row, side in enumerate(("upper", "lower")):
            time_ax, phase_ax, profile, heat = axes[row]
            x = frames[0][side]["x_c"]
            previous = np.zeros_like(x, dtype=bool)
            selected = None
            bins = np.zeros((40, len(x)))
            counts = np.zeros(40)
            for (time, phase, *_), frame in zip(history, frames):
                cf = frame[side]["Cf"]
                velocity = frame[side]["relative_tangent"]
                events = candidates(x, cf, velocity, previous)
                previous = (cf < 0) & (velocity < 0)
                b = min(int(phase*len(bins)), len(bins)-1)
                bins[b] += cf
                counts[b] += 1
                if events:
                    selected = time, cf, events
                else:
                    writer.writerow([time, phase, side, None, None])
                for pair in events:
                    writer.writerow([time, phase, side, *pair])
                    for position, color in zip(pair, ("tab:red", "tab:blue")):
                        if position is not None:
                            time_ax.scatter(time, position, c=color, s=8)
                            phase_ax.scatter(phase, position, c=color, s=8)
            if selected is not None:
                time, cf, events = selected
            profile.plot(x, cf, color="black")
            profile.axhline(0, color="gray", lw=.7)
            for j, (label, color) in enumerate(zip(("separation", "reattachment"), ("tab:red", "tab:blue"))):
                points = [pair[j] for pair in events if pair[j] is not None]
                profile.scatter(points, np.zeros(len(points)), color=color, label=label)
            profile.set(xlabel="x/c", ylabel="Cf", title=f"{side} at t={time:.4g}")
            profile.legend(fontsize=8)
            for ax, label in [(time_ax, "Time"), (phase_ax, "Phase")]:
                ax.set(xlabel=label, ylabel=f"{side} x/c", ylim=(0, 1))
                ax.set_xlim(0, history[-1, 0] if label == "Time" else 1)
                if not ax.collections:
                    ax.text(.5, .5, "No persistent crossings", ha="center", transform=ax.transAxes)
            means = np.ma.masked_where(np.broadcast_to(counts[:, None] == 0, bins.shape),
                                       bins/np.maximum(counts[:, None], 1))
            limit = max(float(abs(means).max()), np.finfo(float).eps)
            mesh = heat.pcolormesh(x, (np.arange(40)+.5)/40, means, shading="nearest",
                                   cmap="coolwarm", vmin=-limit, vmax=limit)
            heat.set(xlabel="x/c", ylabel="Phase", title=f"{side} mean Cf")
            fig.colorbar(mesh, ax=heat)
    fig.savefig(destination/"separation.png")
    fig.clear()
