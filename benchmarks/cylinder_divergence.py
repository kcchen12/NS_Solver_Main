"""Untimed stationary-cylinder replay. Never write to the input study."""
import argparse
from copy import copy
import csv
import os
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from src.backends.threading_config import configure_thread_environment

if __name__ == "__main__":
    configure_thread_environment(pardiso=True)

import numpy as np

from benchmarks.cylinder_report import write
from benchmarks.openmp import make_solver
from src.solver import projection
from src.solver.operators import divergence


def regions(s):
    """Partition cells by the actual stationary face masks and BC stencil."""
    u, v = s.ibm.mask_u, s.ibm.mask_v
    count = sum(face.astype(int) for face in (u[1:], u[:-1], v[:, 1:], v[:, :-1]))
    edge = np.ones_like(count, dtype=bool)
    edge[2:-2, 2:-2] = False
    return dict(interface=(count > 0) & (count < 4), solid=count == 4,
                boundary=edge & (count == 0), interior=~edge & (count == 0))


def trace_step(s, masks):
    """Observe the real serial step, plus a copy corrected with unmodified phi."""
    grid = s.grid
    dt = s.suggest_dt(cfl_target=0.25)
    solve, correct = s._poisson.solve, s._correct_fields
    post, apply = projection.apply_post_correction_bc, s.ibm.apply
    stages = {}
    meta = {}
    flux = {}
    raw = None
    shadow = copy(s)
    shadow.p = np.empty_like(s.p)

    def observe(name, u, v):
        stages[name] = divergence(u, v, grid)
        flux[name] = np.dot(u[-1]-u[0], grid.dy_cells) + np.dot(v[:, -1]-v[:, 0], grid.dx_cells)

    def pressure(rhs):
        nonlocal raw
        phi = solve(rhs)
        raw = phi.copy()
        meta["residual"] = s._poisson.relative_residual(rhs, raw)
        return phi

    def correction(u, v, phi, dt):
        observe("predictor", u, v)
        a, b = u.copy(), v.copy()
        shadow._correct_fields(a, b, raw, dt)
        observe("raw_projection", a, b)
        correct(u, v, phi, dt)
        observe("corrected", u, v)

    def boundary(u, v, *args, **kwargs):
        post(u, v, *args, **kwargs)
        observe("velocity_bc", u, v)

    def force(u, v, *args, **kwargs):
        result = apply(u, v, *args, **kwargs)
        if kwargs.get("return_face_forcing"):
            observe("ibm_force", u, v)
        return result

    with patch.object(s._poisson, "solve", pressure), patch.object(s, "_correct_fields", correction), \
            patch.object(projection, "apply_post_correction_bc", boundary), patch.object(s.ibm, "apply", force):
        s.step(dt)
    observe("final", s.u, s.v)
    final = stages["final"]
    peak = np.unravel_index(np.argmax(abs(final)), final.shape)
    area = grid.dx_cells[:, None] * grid.dy_cells[None, :]
    meta.update(dt=dt, time=s.t)
    rows = []
    previous = None
    for stage, d in stages.items():
        magnitude = abs(d)
        i, j = np.unravel_index(np.argmax(magnitude), d.shape)
        row = dict(stage=stage, i=i, j=j, x=grid.xc[i], y=grid.yc[j],
                   region=next(name for name, mask in masks.items() if mask[i, j]),
                   maximum=magnitude[i, j], signed=d[i, j], at_final_peak=d[peak],
                   net_flux=flux[stage], integrated_divergence=np.sum(area*d),
                   delta_inf=None if previous is None else abs(d-previous).max(),
                   rms=np.sqrt(np.sum(area*d*d)/area.sum()), **meta)
        for name, mask in masks.items():
            row[name + "_max"] = magnitude[mask].max() if mask.any() else None
        rows.append(row)
        previous = d
    return rows


def serial_history(path, grid):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["mode"] == "serial" and r["rep"] == "1"
                and int(r["nx"]) == int(r["ny"]) == grid and r["status"] == "ok"]
    history = {int(r["step"]): r for r in rows}
    if not rows or len(history) != len(rows):
        raise ValueError("expected one serial history for repetition 1 at this grid")
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", type=int, default=128)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--pilot-steps", type=Path)
    parser.add_argument("--out", type=Path, default=Path("output/divergence") / uuid4().hex)
    args = parser.parse_args()
    if args.grid < 32 or args.grid % 2 or args.steps < 1:
        parser.error("use an even grid >=32 and positive steps")
    local_check = ((args.grid <= 128 and args.steps <= 12)
                   or (args.grid <= 512 and args.steps == 1))
    if not local_check and not (
            os.getenv("SLURM_JOB_ID") and os.getenv("SLURM_STEP_ID", "").isdigit()):
        parser.error("run pilot replays in a compute-node srun step")
    pilot = serial_history(args.pilot_steps, args.grid) if args.pilot_steps else {}
    if pilot and not all(step in pilot for step in range(1, args.steps+1)):
        parser.error("pilot must include every requested step including warm-up")
    args.out.mkdir(parents=True, exist_ok=False)
    reports = args.out / "reports"
    reports.mkdir()
    s = make_solver(args.grid, args.grid, "stationary")
    masks = regions(s)
    rows = []
    try:
        for step in range(1, args.steps+1):
            stages = trace_step(s, masks)
            final = stages[-1]
            if pilot:
                ref = pilot[step]
                final.update(pilot_divergence_error=abs(final["maximum"]-float(ref["divergence"])),
                             pilot_dt_error=abs(final["dt"]-float(ref["dt"])))
            rows.extend(dict(step=step, window=pilot[step]["window"] if pilot else "replay", **row)
                        for row in stages)
    finally:
        s._poisson.close()
    write(reports, "divergence_stages", rows)
    finals = [r for r in rows if r["stage"] == "final"]
    write(reports, "divergence_peaks", finals)
    print(reports)
    for window in dict.fromkeys(r["window"] for r in finals):
        group = [r for r in finals if r["window"] == window]
        peak = max(group, key=lambda r: r["maximum"])
        print(window, len(group), "peak regions", {r["region"] for r in group},
              "largest", peak["maximum"], "step", peak["step"], "cell", peak["i"], peak["j"])
        for stage in dict.fromkeys(r["stage"] for r in rows):
            subset = [r for r in rows if r["window"] == window and r["stage"] == stage]
            print(stage, "maxima", {k: float(max(r[k] for r in subset if r[k] is not None))
                  for k in ("maximum", "interface_max", "boundary_max", "interior_max")})
        if pilot:
            for key in ("pilot_divergence_error", "pilot_dt_error"):
                print("max", key, max(r[key] for r in group))


if __name__ == "__main__":
    main()
