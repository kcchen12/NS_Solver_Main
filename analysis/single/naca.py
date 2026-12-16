"""Plots for closed airfoils on MAC grids."""
import numpy as np


def plot_fields(solver, path):
    from matplotlib.figure import Figure
    g, ib = solver.grid, solver.ibm
    u = (solver.u[1:] + solver.u[:-1])/2
    v = (solver.v[:, 1:] + solver.v[:, :-1])/2
    curl = np.gradient(v, g.xc, axis=0) - np.gradient(u, g.yc, axis=1)
    fig = Figure(figsize=(12, 7), layout="constrained")
    axes = fig.subplots(2, 2)
    for ax, label, field in zip(axes.flat, ["MAC solid faces", "Pressure", "Speed", "Vorticity"],
                                [None, solver.p, np.hypot(u, v), curl]):
        if field is None:
            for k in "uv":
                m = getattr(ib, "mask_"+k)
                ax.scatter(getattr(ib, "_"+k+"_x")[m], getattr(ib, "_"+k+"_y")[m], s=6, label=k)
            ax.legend(loc="lower center", bbox_to_anchor=(.5, -.7), ncol=2)
        else:
            mesh = ax.pcolormesh(g.xf, g.yf, field.T, cmap="viridis" if label == "Speed" else "coolwarm")
            fig.colorbar(mesh, ax=ax)
        for side in ("upper", "lower"):
            xy = ib.airfoil.surface(solver.t, side)[1]
            ax.plot(*xy.T, color="black", lw=1)
        ax.set(aspect="equal", title=label)
    fig.savefig(path, dpi=150)
    fig.clear()

def probe(field, xgrid, ygrid, points, foil, time):
    """Reject clamped probes and any bilinear stencil touching solid."""
    from src.geometry.shapes import FaceMasks
    from .aerodynamics import _sample_bilinear_points
    x, y = points.T
    i, j = np.searchsorted(xgrid, x), np.searchsorted(ygrid, y)
    if (i.min() < 1 or j.min() < 1 or i.max() >= len(xgrid) or j.max() >= len(ygrid)):
        raise ValueError("exterior probe outside grid")
    for a in (i-1, i):
        for b in (j-1, j):
            if FaceMasks().mask_at(foil.shape, foil.pose(time), xgrid[a], ygrid[b]).any():
                raise ValueError("probe stencil touches solid")
    return _sample_bilinear_points(field, xgrid, ygrid, x, y)


def sample(grid, foil, time, side, u, v, p, nu, speed, rho=1., p_inf=None):
    """Recover pressure and signed relative shear on one side."""
    z, xy, tangent, normal = foil.surface(time, side)
    if speed <= 0 or rho <= 0 or nu <= 0:
        raise ValueError("positive reference quantities required")
    if p_inf is None:
        p_inf = p[0].mean()
    # Use spacing around the body rather than stretched far-field cells.
    def spacing(faces, coords):
        i = np.searchsorted(faces, coords)
        return np.diff(faces)[max(0, i.min()-6):i.max()+6].max()

    d = 2*max(spacing(grid.xf, xy[:, 0]), spacing(grid.yf, xy[:, 1]))

    def exterior(distance):
        pos = xy + distance*normal
        a = probe(u, grid.xf, grid.yc, pos, foil, time)
        b = probe(v, grid.xc, grid.yf, pos, foil, time)
        pressure = probe(p, grid.xc, grid.yc, pos, foil, time)
        ur, vr = foil.velocity(time, pos[:, 1], pos[:, 0])
        return (a-ur)*tangent[:, 0] + (b-vr)*tangent[:, 1], pressure

    near, p1 = exterior(d)
    far, p2 = exterior(2*d)
    pressure = 2*p1-p2
    ds = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    distance = np.r_[0., ds.cumsum()]
    vn = foil.actuator.normal_speed(foil, time, side, z)
    shear = rho*nu*((4*near-far)/(2*d) + np.gradient(vn, distance))
    # Incompressibility gives d_n u_n = -t dot d_s(vn n).
    normal_stress = -2*rho*nu*vn*(tangent*np.gradient(normal, distance, axis=0)).sum(axis=1)
    q = .5*rho*speed**2
    cp = rho*(pressure-p_inf)/q
    cf = shear/q
    arc = distance/foil.chord
    traction = cf[:, None]*tangent + (normal_stress/q-cp)[:, None]*normal
    arm = (xy - [foil.x, foil.state(time)[0]])/foil.chord
    moment = arm[:, 0]*traction[:, 1]-arm[:, 1]*traction[:, 0]
    values = np.column_stack((traction, moment))
    loads = ((values[1:]+values[:-1])*.5*ds[:, None]).sum(axis=0)/foil.chord
    data = dict(x_c=z, s_c=arc, x=xy[:, 0], y=xy[:, 1], pressure=rho*pressure,
                Cp=cp, tau=shear, Cf=cf, relative_tangent=near, normal_speed=vn)
    if not np.isfinite(list(data.values())).all():
        raise ValueError("nonfinite surface data")
    return data, loads


def report(args, destination):
    import csv
    from pathlib import Path
    from types import SimpleNamespace
    from matplotlib.figure import Figure
    from src.geometry.setup import configure_bodies, _kinematic_viscosity
    from src.solver.ibm import ImmersedBoundary
    from src.io_utils import load_prepared_grid
    from src.solver.runtime_grid import _grid_metadata_path, _grid_matches_args
    from src.io_utils import load_grid_metadata_dict

    grid_path = _grid_metadata_path(args)
    grid = load_prepared_grid(grid_path)
    if not _grid_matches_args(load_grid_metadata_dict(grid_path), grid, args):
        raise ValueError("case grid does not match snapshots")
    ib = ImmersedBoundary(grid)
    radius = configure_bodies(ib, args, False)
    foil = ib.airfoil
    nu = _kinematic_viscosity(args, args.inflow_u, radius)
    paths = list(Path(args.outdir).glob("snap_*.npz"))
    if not paths or foil is None:
        raise ValueError("expected closed airfoil snapshots")
    destination.mkdir(parents=True, exist_ok=False)
    history, frames = [], []
    with (destination/"surface.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        for path in sorted(paths, key=lambda p: float(p.stem[5:])):
            with np.load(path) as fields:
                time = float(fields["t"])
                u, v, p = (fields[k] for k in "uvp")
                recorded = [fields["meta_"+key] for key in (
                    "cylinder_center_y", "airfoil_angle_rad", "airfoil_speed", "cylinder_omega",
                    "airfoil_chord", "airfoil_pivot", "cylinder_center_x")]
                if not np.allclose(recorded, [*foil.state(time), foil.chord, foil.pivot, foil.x],
                                   rtol=1e-12, atol=1e-12):
                    raise ValueError("snapshot motion mismatch")
            phase = (time*foil.motion.frequency) % 1
            frame, loads = {}, np.zeros(3)
            for side in ("upper", "lower"):
                data, part = sample(grid, foil, time, side, u, v, p, nu, args.inflow_u)
                if not history and not frame:
                    writer.writerow(["time", "phase", "side", *data])
                writer.writerows([time, phase, side, *row] for row in zip(*data.values()))
                frame[side] = data
                loads += part
            boundary_flux = (np.dot(u[-1]-u[0], grid.dy_cells)
                             + np.dot(v[:, -1]-v[:, 0], grid.dx_cells))
            history.append([time, phase, *loads, *foil.actuator.metrics(foil, time, args.inflow_u),
                            boundary_flux])
            frames.append(frame)
    ib.update_airfoil(time)
    plot_fields(SimpleNamespace(grid=grid, ibm=ib, t=time, u=u, v=v, p=p), destination/"fields.png")
    history = np.array(history)
    with (destination/"loads.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "phase", "Cd", "Cl", "Cm", "mass_flux", "Cmu",
                         "kinetic_power_proxy", "boundary_flux", "Cl_over_Cd"])
        for row in history:
            ratio = row[3]/row[2] if row[2] > np.sqrt(np.finfo(float).eps) else None
            writer.writerow([*row, ratio])
    fig = Figure(layout="constrained")
    axes = fig.subplots(3, 1, sharex=True)
    for ax, label, series in zip(axes, ["Cd", "Cl", "Cm"], history.T[2:]):
        ax.plot(history[:, 0], series)
        ax.set_ylabel(label)
    axes[-1].set_xlabel("Time")
    fig.savefig(destination/"loads.png")
    fig.clear()
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(2, 2)
    for col, side in enumerate(frame):
        for ax, key in zip(axes[:, col], ("Cp", "Cf")):
            for i in np.unique(np.linspace(0, len(frames)-1, 5, dtype=int)):
                data = frames[i][side]
                ax.plot(data["x_c"], data[key], label=f"t={history[i,0]:.3g}, phase={history[i,1]:.3f}")
            ax.set(title=side, xlabel="x/c", ylabel=key)
            ax.legend(fontsize=7)
    fig.savefig(destination/"surface.png")
    fig.clear()
    from .separation import separation_report
    separation_report(history, frames, destination)
    return history


if __name__ == "__main__":
    from pathlib import Path
    from src.configuration.cli import parse_args
    options = parse_args()
    report(options, Path(options.outdir)/"surface")
