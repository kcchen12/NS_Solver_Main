"""Paired summaries for completed NACA runs in a study manifest."""
import csv
from copy import deepcopy
import json
from types import SimpleNamespace
import uuid

import numpy as np

from analysis.single.naca import report
from src.configuration import tomllib
from src.geometry.setup import _kinematic_viscosity, _resolve_airfoil_geometry


def comparison_key(document):
    inputs = deepcopy(document)
    for body in inputs["bodies"]:
        motion = body.get("motion", {})
        for key in list(motion):
            if key.startswith("airfoil_slot_"):
                del motion[key]
    inputs.get("output", {}).pop("outdir", None)
    return json.dumps(inputs, sort_keys=True)


def summarize(directory, plans):
    rows, controls = [], {}
    for info, inputs in plans:
        work = directory/info["id"]
        config = tomllib.loads((work/"resolved_config.toml").read_text(encoding="utf8"))
        args = SimpleNamespace(**config["resolved"])
        target = work/"naca"
        if not target.exists():
            temp = work/("naca-"+uuid.uuid4().hex)
            report(args, temp)
            temp.rename(target)
        data = np.atleast_1d(np.genfromtxt(target/"loads.csv", names=True, delimiter=","))
        dt = np.diff(data["time"])
        def mean(key):
            series = data[key]
            if not len(dt):
                return series[0]
            return np.average(.5*(series[1:]+series[:-1]), weights=dt)

        speed = args.inflow_u
        chord = _resolve_airfoil_geometry(args, args.cylinder_radius)[0]
        nu = _kinematic_viscosity(args, speed, args.cylinder_radius)
        key = comparison_key(inputs)
        row = dict(run=info["id"], **info["parameters"], Re_c=speed*chord/nu,
                   reduced_frequency=np.pi*args.airfoil_frequency*chord/speed,
                   St_h=2*args.airfoil_frequency*abs(args.airfoil_heave)/speed,
                   start=data["time"][0], end=data["time"][-1],
                   **{k: mean(k) for k in ("Cd", "Cl", "Cm", "Cmu", "kinetic_power_proxy")})
        row["Cl_over_Cd"] = row["Cl"]/row["Cd"] if row["Cd"] > np.sqrt(np.finfo(float).eps) else None
        if args.airfoil_slot_amplitude == 0:
            controls[key] = row
        rows.append((key, row))

    for key, row in rows:
        base = controls.get(key)
        row["baseline"] = base["run"] if base else None
        for name in ("Cl", "Cd", "Cm"):
            row["delta_"+name] = row[name]-base[name] if base else None
    temp = directory/"naca_summary.tmp"
    with temp.open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0][1]))
        writer.writeheader()
        writer.writerows(row for _, row in rows)
    temp.replace(directory/"naca_summary.csv")
