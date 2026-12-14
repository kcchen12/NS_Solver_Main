"""Convert a legacy simulation, experiment, and post-processing TXT set."""

import argparse
from pathlib import Path
import warnings

from src.configuration.legacy import ConfigParser
from src.configuration import FIELDS, flatten, location, write_toml


def convert(run, experiment=None, post=None):
    data, bodies = {}, {}
    for scope, path in (("run", run), ("experiment", experiment), ("post", post)):
        if path is None:
            continue
        if not Path(path).is_file():
            raise ValueError(f"legacy config does not exist: {path}")
        source = ConfigParser(path)
        for key, raw in source.get_all().items():
            name = FIELDS[scope].get(key)
            if name is None:
                warnings.warn(f"{path}: unused legacy setting {key}={raw!r}; retained in the TXT source")
                continue
            if name == "number_or_off":
                value = "off" if raw.lower() == "off" else float(raw)
            else:
                resolved_type = {"bool": bool, "str": str, "float": float, "int": int}[name]
                value = source.get(key, None, resolved_type)
                if value is None:
                    raise ValueError(f"{path}: invalid {name} setting {key}={raw!r}")
            (table,), role = location(scope, key)
            group = data if role is None else bodies.setdefault(role, {"role": role})
            group.setdefault(table, {})[key] = value
    if bodies:
        data["bodies"] = [bodies[role] for role in ("primary", "downstream") if role in bodies]
    flatten(data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--post", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        config = convert(args.run, args.experiment, args.post)
        if args.out.exists():
            raise ValueError(f"output already exists: {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_toml(args.out, config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
