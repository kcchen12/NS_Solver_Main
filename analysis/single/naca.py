"""Plots for closed airfoils on MAC grids."""
import numpy as np


def plot_fields(solver, path):
    import matplotlib.pyplot as plt
    g, ib = solver.grid, solver.ibm
    u = (solver.u[1:] + solver.u[:-1])/2
    v = (solver.v[:, 1:] + solver.v[:, :-1])/2
    curl = np.gradient(v, g.xc, axis=0) - np.gradient(u, g.yc, axis=1)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for ax, label, field in zip(axes.flat, ["MAC solid faces", "Pressure", "Speed", "Vorticity"],
                                [None, solver.p, np.hypot(u, v), curl]):
        if field is None:
            for k in "uv":
                m = getattr(ib, "mask_"+k)
                ax.scatter(getattr(ib, "_"+k+"_x")[m], getattr(ib, "_"+k+"_y")[m], s=6, label=k)
            ax.legend()
        else:
            mesh = ax.pcolormesh(g.xf, g.yf, field.T, cmap="viridis" if label == "Speed" else "coolwarm")
            fig.colorbar(mesh, ax=ax)
        for side in ("upper", "lower"):
            xy = ib.airfoil.surface(solver.t, side)[1]
            ax.plot(*xy.T, color="black", lw=1)
        ax.set(aspect="equal", title=label)
    fig.savefig(path, dpi=150)
    plt.close(fig)
