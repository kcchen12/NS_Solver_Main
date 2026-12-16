import os
from pathlib import Path
import sys

import numpy as np
import pytest

from src.geometry.airfoil import Airfoil
from src.configuration.cli import parse_args
from src.solver.simulation import simulate

ROOT = Path(__file__).resolve().parents[1]


def test_geometry():
    foil = Airfoil(2, 3, chord=2, points=501)
    z, upper, t, n = foil.surface(0, "upper")
    lower = foil.surface(0, "lower")[1]
    np.testing.assert_allclose(upper[:, 1]+lower[:, 1], 6)
    assert max(upper[:, 1]-lower[:, 1])/2 == pytest.approx(.12, abs=.0001)
    np.testing.assert_array_equal(upper[[0, -1]], lower[[0, -1]])
    np.testing.assert_allclose((t*n).sum(axis=1), 0, atol=1e-15)
    assert np.all(n[1:, 1] > 0)
    rotated = Airfoil(2, 3, 2, angle=90, points=501).surface(0, "upper")[1]
    np.testing.assert_allclose(rotated, np.column_stack((5-upper[:, 1], 1+upper[:, 0])))


def options(monkeypatch, path, name="smoke"):
    argv = ["main.py", "--config", str(ROOT/"cases"/"naca0012"/(name+".toml")),
            "--outdir", str(path), "--results-dir", str(path/"results"),
            "--backend", os.getenv("NACA_BACKEND", "numpy"),
            "--threads", os.getenv("NACA_THREADS", "1")]
    monkeypatch.setattr(sys, "argv", argv)
    return parse_args()


def test_stationary(monkeypatch, tmp_path):
    path = Path(os.getenv("NACA_OUTPUT", tmp_path))
    for name, angle in [("stationary0", 0), ("stationary10", -10)]:
        assert options(monkeypatch, tmp_path, name).airfoil_angle_deg == angle
    args = options(monkeypatch, path/"fixed")
    s = simulate(args)
    assert s.t == pytest.approx(args.t_end)
    assert s.ibm.airfoil.chord == 1
    for field, mask in [(s.u, s.ibm.mask_u), (s.v, s.ibm.mask_v)]:
        assert mask.any() and np.all(field[mask] == 0)
        assert np.isfinite(field).all()
    np.testing.assert_allclose(s.v, -s.v[:, ::-1], atol=1e-10)
    assert abs(s.last_ibm_force_y) < 1e-10
    if "NACA_OUTPUT" in os.environ:
        from analysis.single.naca import plot_fields
        plot_fields(s, path/"fixed.png")
        np.savetxt(path/"fixed.txt", [[s.t, s.last_ibm_force_y, abs(s.divergence()).max()]],
                   header="time IBM_y max_abs_div")

@pytest.mark.parametrize("name", ["heave", "pitch", "combined", "coordinated"])
def test_motion(name, monkeypatch, tmp_path):
    from src.geometry.setup import configure_bodies
    from src.grid import CartesianGrid
    from src.ibm import ImmersedBoundary

    args = options(monkeypatch, tmp_path, name)
    ib = ImmersedBoundary(CartesianGrid(96, 64, lx=3, ly=2))
    configure_bodies(ib, args, False)
    foil = ib.airfoil
    assert foil.motion.frequency == 1.
    for time in (.064, .38):
        eps = 1e-6
        xy = foil.surface(time, "upper")[1]
        velocity = np.column_stack(foil.velocity(time, xy[:, 1], xy[:, 0]))
        diff = (foil.surface(time+eps, "upper")[1]-foil.surface(time-eps, "upper")[1])/(2*eps)
        np.testing.assert_allclose(velocity, diff, atol=2e-9)
        if name == "coordinated":
            _, a, v, _ = foil.state(time)
            assert a + np.arctan(v) == pytest.approx(0.)
    np.testing.assert_allclose(foil.state(.38), foil.state(1.38), atol=1e-14)


def test_moving_restart(monkeypatch, tmp_path):
    path = Path(os.getenv("NACA_OUTPUT", tmp_path))
    args = options(monkeypatch, path/"moving", "combined")
    args.t_end = .05
    s = simulate(args)
    ib = s.ibm
    u, v = ib.airfoil.velocity(s.t, ib._u_y[ib.mask_u], ib._v_x[ib.mask_v])
    assert np.max(abs(u)) > 0
    np.testing.assert_array_equal(s.u[ib.mask_u], u)
    np.testing.assert_array_equal(s.v[ib.mask_v], v)
    args.resume_from = str(sorted((path/"moving").glob("snap_*.npz"))[0])
    args.outdir = str(tmp_path/"resumed")
    other = simulate(args)
    for field in "uvp":
        np.testing.assert_allclose(getattr(s, field), getattr(other, field), atol=1e-12, rtol=1e-12)
    if "NACA_OUTPUT" in os.environ:
        from analysis.single.naca import plot_fields
        plot_fields(s, path/"moving.png")
        from analysis.single.naca import report
        args.outdir = str(path/"moving")
        assert np.isfinite(report(args, path/"moving_surface")).all()

def test_stress_refinement():
    from src.grid import CartesianGrid
    from src.geometry.motion import Flapping
    from analysis.single.naca import sample
    foil = Airfoil(1, 1, motion=Flapping(.1, .2, 1))
    time = 0.
    _, xy, tangent, normal = foil.surface(time, "upper")
    k = 50
    errors = []
    for cells in (32, 64, 128):
        g = CartesianGrid(3*cells, 2*cells, lx=3, ly=2)
        u, v = foil.velocity(time, g.yc[None, :], g.xc[:, None])
        def tangential(x, y):
            r = (x[:, None]-xy[k, 0])*normal[k, 0] + (y[None, :]-xy[k, 1])*normal[k, 1]
            return 2*r+r**3
        u = u + tangent[k, 0]*tangential(g.xf, g.yc)
        v = v + tangent[k, 1]*tangential(g.xc, g.yf)
        p = 3+g.xc[:, None]+2*g.yc[None, :]
        data, _ = sample(g, foil, time, "upper", u, v, p, .1, 2., rho=3., p_inf=3.)
        np.testing.assert_allclose(data["Cp"], (xy[:, 0]+2*xy[:, 1])/2, atol=1e-13)
        errors.append(abs(data["Cf"][k]-.1))
    # Cubic truncation and interpolation contribute O(dx²) at this point.
    assert errors[2] < errors[1] < errors[0] < .001
    if "NACA_OUTPUT" in os.environ:
        np.savetxt(Path(os.environ["NACA_OUTPUT"])/"shear_error.txt", errors)


def test_surface_report(monkeypatch, tmp_path):
    from analysis.single.naca import report
    path = Path(os.getenv("NACA_OUTPUT", tmp_path))
    args = options(monkeypatch, path/"surface_run")
    simulate(args)
    history = report(args, path/"surface")
    np.testing.assert_allclose(history[:, 3:5], 0, atol=1e-11)
    assert np.isfinite(history).all()

def test_separation():
    from analysis.single.separation import candidates
    x = np.linspace(0., 1., 201)
    cf = (x-.3)*(x-.7)
    past = cf < 0
    np.testing.assert_allclose(candidates(x, cf, cf, past), [[.3, .7]])
    assert not candidates(x, cf, cf, ~past)
    assert not candidates(x, cf, abs(cf), past)
    assert candidates(x, -cf, -cf, ~past) == [(pytest.approx(.7), None)]
    for lo, hi in ((.01, .2), (.45, .46), (.96, .99)):
        f = (x-lo)*(x-hi)
        assert candidates(x, f, f, f < 0) == []
    f = .413-x
    assert candidates(x, f, f, f < 0) == [(pytest.approx(.413), None)]
    f = cf*(x-.8)*(x-.9)
    np.testing.assert_allclose(candidates(x, f, f, f < 0), [[.3, .7], [.8, .9]])

def check_solution(s):
    """Projection residual away from reset faces and outer BC stencils."""
    if not all(np.isfinite(a).all() for a in (s.u, s.v, s.p)):
        raise ValueError("nonfinite solution")
    ib = s.ibm
    touched = ib.mask_u[:-1] | ib.mask_u[1:] | ib.mask_v[:, :-1] | ib.mask_v[:, 1:]
    interior = np.zeros_like(touched)
    interior[2:-2, 2:-2] = True
    div = abs(s.divergence())
    bulk = div[interior & ~touched].max()
    # Second-order Poisson conditioning scales with N² on uniform grids.
    eps = np.finfo(float).eps
    scale = max(abs(s.u).max()/s.grid.dx_min, abs(s.v).max()/s.grid.dy_min)
    if bulk > eps*max(s.grid.nx, s.grid.ny)**2*scale:
        raise ValueError(f"exterior divergence {bulk}")
    return bulk, div[touched].max(), div.max()


def test_cycle(monkeypatch, tmp_path):
    path = Path(os.getenv("NACA_OUTPUT", tmp_path))
    args = options(monkeypatch, path/"cycle", "combined")
    args.t_end = 1.2  # startup + one period
    args.save_dt = .025
    rows = []
    from src.solver.projection import FractionalStepSolver
    step = FractionalStepSolver.step

    def checked(s, dt):
        step(s, dt)
        rows.append([s.t, *check_solution(s), s.cfl(dt)])

    monkeypatch.setattr(FractionalStepSolver, "step", checked)
    s = simulate(args)
    assert s.t == pytest.approx(args.t_end)
    np.savetxt(path/"cycle.txt", rows, header="t bulk_div IBM_div max_div CFL")
    assert np.max(np.array(rows)[:, -1]) < 1  # advective Courant bound
    if "NACA_OUTPUT" in os.environ:
        from analysis.single.naca import report
        history = report(args, path/"cycle_surface")
        assert history[-1, 0] == pytest.approx(1.2)
    s.u[10, 10] += 1
    with pytest.raises(ValueError, match="divergence"):
        check_solution(s)
    for value in (np.nan, np.inf):
        s.u[10, 10] = value
        with pytest.raises(ValueError, match="nonfinite"):
            check_solution(s)

@pytest.mark.parametrize("side", ["upper", "lower"])
def test_balanced_actuation(side):
    from src.grid import CartesianGrid
    from src.geometry.actuation import SlotPair
    from src.geometry.motion import Flapping
    from src.ibm import ImmersedBoundary
    from src.operators import divergence
    grid = CartesianGrid(192, 128, lx=3, ly=2)
    slot = SlotPair(.1, side=side, frequency=1., ramp=.2)
    foil = Airfoil(1., 1., motion=Flapping(.04, .1, 1.), actuator=slot)
    ib = ImmersedBoundary(grid)
    ib.airfoil = foil
    for time in (.1, .25, .75):
        flux, cmu, power = slot.metrics(foil, time, 1.)
        assert abs(flux) < 1e-15 and cmu > 0 and power > 0
        a, b = slot.faces(foil, time, grid)
        np.testing.assert_allclose(divergence(a, b, grid), 0, atol=1e-13)
        u, v = np.zeros_like(a), np.zeros_like(b)
        ib.apply(u, v, time=time)
        interior = ib.mask_u[1:] & ib.mask_u[:-1] & ib.mask_v[:, 1:] & ib.mask_v[:, :-1]
        assert interior.any()
        np.testing.assert_allclose(divergence(u, v, grid)[interior], 0, atol=1e-13)
        assert np.any(b[ib.mask_v])


def test_control_run(monkeypatch, tmp_path):
    from analysis.single.naca import report
    path = Path(os.getenv("NACA_OUTPUT", tmp_path))
    off = options(monkeypatch, tmp_path/"off", "uncontrolled")
    base = options(monkeypatch, tmp_path/"base", "stationary0")
    base.t_end = off.t_end = .01
    s, baseline = simulate(off), simulate(base)
    for field in "uvp":
        np.testing.assert_array_equal(getattr(s, field), getattr(baseline, field))
    args = options(monkeypatch, path/"controlled", "controlled")
    args.t_end = .01
    on = simulate(args)
    check_solution(on)
    assert np.max(abs(on.v-s.v)) > 0.
    history = report(args, path/"control_surface")
    assert np.all(history[:, 6] > 0)
    np.testing.assert_allclose(history[:, 5], 0, atol=1e-15)

def test_channel_adapter():
    from src.geometry.actuation import PortConditions, SlotPair, coupled_pair
    class Stub:
        def volume_rate(self, ports):
            return ports.downstream-ports.upstream

    for rate in (-.01, 0., .01):
        ports = PortConditions(.1, 0., rate, 1., .01)
        pair = coupled_pair(Stub(), ports, SlotPair(frequency=1., ramp=2.), 2.)
        assert 2*pair.profile(pair.center, ports.time)[0] == pytest.approx(rate)
        assert abs(pair.metrics(Airfoil(1., 1., 2.), ports.time, 1.)[0]) < 1e-15

def test_airfoil_study():
    from analysis.studies.naca import comparison_key
    from studies.run import expand
    plans = list(expand(ROOT/"studies/naca0012.toml"))
    assert len(plans) == 2 and plans[0][0]["id"] != plans[1][0]["id"]
    assert comparison_key(plans[0][1]) == comparison_key(plans[1][1])
    plans[1][1]["fluid"]["re"] *= 2
    assert comparison_key(plans[0][1]) != comparison_key(plans[1][1])

def test_stage_times_and_moment(monkeypatch, tmp_path):
    from src.solver.ibm import ImmersedBoundary
    times = []
    original = ImmersedBoundary.apply

    def record(self, *args, **kwargs):
        times.append(kwargs["time"])
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ImmersedBoundary, "apply", record)
    args = options(monkeypatch, tmp_path, "combined")
    args.t_end = .002
    s = simulate(args)
    np.testing.assert_allclose(times, [0, 0, .002, .001, .002, .002, .002], atol=1e-16)
    ib = s.ibm
    y = ib.airfoil.state(s.t)[0]
    fx = -s.last_ibm_forcing_u*ib._u_control_area
    fy = -s.last_ibm_forcing_v*ib._v_control_area
    moment = np.sum((ib._v_x-ib.airfoil.x)*fy)-np.sum((ib._u_y-y)*fx)
    assert moment == pytest.approx(ib.airfoil_moment, abs=1e-13)
