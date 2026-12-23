"""Structured configuration and compatibility adapter for the current driver."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

from src.configuration.legacy import ConfigParser
from src.configuration.schema import FIELDS
from src.backends.threading_config import requested_threads


def location(scope, key):
    """Canonical table and body role for an existing driver field."""
    if key.startswith(("airfoil_heave", "airfoil_pitch", "airfoil_frequency",
                       "airfoil_ramp", "airfoil_mode", "airfoil_slot_", "airfoil_max_dt")):
        return ("motion",), "primary"
    if key.startswith("cylinder_downstream"):
        return ("geometry",), "downstream"
    if key == "cylinder" or key.startswith(("cylinder_", "ibm_", "airfoil_", "polygon_")):
        table = ("structure" if key.startswith("cylinder_free_") else
                 "motion" if key.startswith(("cylinder_translation_", "cylinder_rotation_"))
                 else "geometry")
        return (table,), "primary"
    if scope != "run":
        return (scope,), None
    if key in {"lx", "ly", "x_min", "x_max", "y_min", "y_max"}:
        return ("domain",), None
    if key in {"nx", "ny", "uniform_grid"} or key.startswith("grid_"):
        return ("grid",), None
    if key.startswith(("bc_", "wall_", "outflow_", "farfield_")):
        return ("boundary",), None
    if key.startswith(("inflow_", "initial_")):
        return ("initial",), None
    if key in {"re", "re_is_cylinder_based"}:
        return ("fluid",), None
    if key in {"t_end", "cfl"}:
        return ("time",), None
    if key.startswith("pressure_"):
        return ("pressure",), None
    if key in {"backend", "threads", "openmp_stage"}:
        return ("backend",), None
    return ("output",), None


KEYS = {key: (scope, dtype) for scope, fields in FIELDS.items() for key, dtype in fields.items()}


def merge(base, override):
    """Merge tables recursively. Arrays and scalars replace whole values."""
    result = deepcopy(base)
    for key, value in override.items():
        before = result.get(key)
        result[key] = merge(before, value) if isinstance(before, dict) and isinstance(value, dict) else deepcopy(value)
    return result


def _validate_value(key, value, dtype):
    number = type(value) in (int, float) and math.isfinite(value)
    valid = {"bool": type(value) is bool, "str": type(value) is str,
             "int": type(value) is int, "float": number,
             "number_or_off": number or value == "off"}
    if not valid[dtype]:
        raise ValueError(f"{key} must be {dtype}, got {value!r}")
    if key in {"nx", "ny"} and value < 2:
        raise ValueError(f"{key} must be at least 2")
    if key in {"re", "cfl", "save_dt", "threads", "pressure_threads"} and value <= 0:
        raise ValueError(f"{key} must be positive")
    if key == "t_end" and value < 0:
        raise ValueError("t_end must be nonnegative")
    choices = {"backend": ("numpy", "openmp"), "pressure_backend": ("scipy", "pardiso"),
               "openmp_stage": ("momentum", "full"), "grid_type": ("uniform", "nonuniform")}
    if key in choices and value not in choices[key]:
        raise ValueError(f"{key} must be one of {', '.join(choices[key])}")


def flatten(document):
    result = {scope: {} for scope in FIELDS}

    def read_table(table, path=(), role=None):
        for key, value in table.items():
            if path == () and role is None and key == "bodies":
                if not isinstance(value, list):
                    raise ValueError("bodies must be an array of tables")
                roles = set()
                for body in value:
                    if not isinstance(body, dict):
                        raise ValueError("each body must be a table")
                    body_role = body.get("role")
                    if body_role not in ("primary", "downstream") or body_role in roles:
                        raise ValueError(f"unsupported or duplicate body role {body_role!r}")
                    roles.add(body_role)
                    read_table({k: v for k, v in body.items() if k != "role"}, role=body_role)
                if "downstream" in roles and "primary" not in roles:
                    raise ValueError("a downstream body requires a primary body")
                continue
            if isinstance(value, dict):
                if path or key not in TABLES[role]:
                    raise ValueError(f"unknown TOML table {'.'.join((*path, key))}")
                read_table(value, (*path, key), role)
                continue
            if key not in KEYS:
                raise ValueError(f"unknown TOML setting {'.'.join((*path, key))}")
            scope, dtype = KEYS[key]
            if location(scope, key) != (path, role):
                raise ValueError(f"{key} is in the wrong TOML table or body")
            _validate_value(key, value, dtype)
            result[scope][key] = value

    read_table(document)
    return result


TABLES = {role: {path[0] for key, (scope, _) in KEYS.items()
                 for path, body in (location(scope, key),) if body == role}
          for role in (None, "primary", "downstream")}


def read_toml(path):
    try:
        with Path(path).open("rb") as source:
            data = tomllib.load(source)
        flatten(data)
        return data
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def parser_for(values, path):
    return ConfigParser(path, values=values)


def case_path(root, name):
    """Resolve a repository case ID without accepting arbitrary file paths."""
    if name == "reference":
        return root / "configs/reference.toml"
    parts = name.split("/")
    if not all(part and part.replace("_", "").replace("-", "").isalnum()
               for part in parts):
        raise ValueError(f"invalid case ID: {name!r}")
    path = (root / "cases").joinpath(*parts).with_suffix(".toml")
    if not path.is_file():
        raise ValueError(f"unknown case: {name!r} (see cases/)")
    return path


def read_inputs(argv, root):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--config")
    selection.add_argument("--case")
    parser.add_argument("--outdir")
    parser.add_argument("--results-dir")
    parser.add_argument("--restart-interpolation-outdir")
    parser.add_argument("--experiment-config")
    parser.add_argument("--post-config")
    parser.add_argument("--study-config", action="append", default=[])
    args, _ = parser.parse_known_args(argv)
    if args.case is not None:
        args.config = str(case_path(root, args.case))
    if args.config is None:
        # Explicit legacy sidecars retain the historical root TXT defaults.
        args.config = str(root / ("config.txt" if args.experiment_config or args.post_config
                                  else "configs/reference.toml"))
    if Path(args.config).suffix.lower() != ".toml":
        if args.study_config:
            raise ValueError("--study-config requires a TOML case")
        args.experiment_config = args.experiment_config or str(root / "experimental_config.txt")
        args.post_config = args.post_config or str(root / "post_config.txt")
        return args, ConfigParser(args.config), ConfigParser(args.experiment_config), ConfigParser(args.post_config)
    if args.experiment_config or args.post_config:
        raise ValueError("put experiment and post settings in the TOML case or a study override")
    data = read_toml(root / "configs/defaults.toml")
    data = merge(data, read_toml(args.config))
    for path in args.study_config:
        override = read_toml(path)
        data = merge(data, override)
        args.outdir = args.outdir or override.get("output", {}).get("outdir")
        args.results_dir = args.results_dir or override.get("output", {}).get("results_dir")
        args.restart_interpolation_outdir = (args.restart_interpolation_outdir or
                                             override.get("post", {}).get("restart_interpolation_outdir"))
    values = flatten(data)
    args.experiment_config = args.post_config = args.config
    return args, *(parser_for(values[scope], args.config) for scope in ("run", "experiment", "post"))


def _literal(value):
    if type(value) is str:
        return json.dumps(value, ensure_ascii=False)
    if type(value) is bool:
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_literal, value)) + "]"
    return repr(value)


def write_toml(path, document, *, exclusive=False):
    """Write scalar and array-of-table data used by this configuration schema."""
    lines = []

    def table(data, path=(), header=None):
        if header:
            lines.extend((header, ""))
        for key, value in data.items():
            if not isinstance(value, dict) and not (isinstance(value, list) and value and isinstance(value[0], dict)):
                lines.append(f"{key} = {_literal(value)}")
        lines.append("")
        for key, value in data.items():
            nested = (*path, key)
            label = ".".join(nested)
            if isinstance(value, dict):
                table(value, nested, f"[{label}]")
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                for item in value:
                    table(item, nested, f"[[{label}]]")

    table(document)
    with Path(path).open("x" if exclusive else "w", encoding="utf8", newline="\n") as handle:
        handle.write("\n".join(lines).lstrip())


def save_resolved(args):
    # Truncated face coordinates are arrays, which need TOML array syntax.
    values = {key: value.tolist() if hasattr(value, "tolist") else value
              for key, value in vars(args).items()}
    directory = Path(args.outdir)
    directory.mkdir(parents=True, exist_ok=True)
    flow_threads = requested_threads(args.threads) if args.backend == "openmp" else 1
    pressure_threads = 1
    if args.pressure_backend == "pardiso":
        pressure_threads = (requested_threads(args.pressure_threads)
                            if args.pressure_threads is not None or args.backend == "numpy"
                            else flow_threads)
    snapshot = {
        "metadata": {"format": "resolved argparse namespace",
                     "flow_threads": flow_threads, "pressure_threads": pressure_threads,
                     "unset": sorted(k for k, v in values.items() if v is None)},
        "resolved": {k: v for k, v in values.items() if v is not None},
    }
    path = directory / "resolved_config.toml"
    try:
        write_toml(path, snapshot, exclusive=True)
    except FileExistsError:
        # A restart in an existing output directory retains both configurations.
        with NamedTemporaryFile(dir=directory, prefix="resolved_config_", suffix=".toml",
                                delete=False) as handle:
            path = handle.name
        write_toml(path, snapshot)

    return Path(path)
