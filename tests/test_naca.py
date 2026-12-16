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
