"""Report saved damper power across a study without launching simulations."""

import argparse
import json
from pathlib import Path

from analysis.single.harvested_power import harvested_power_report_lines
from src.configuration import tomllib


def reports(directory, t_min=None):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    for run in manifest["runs"]:
        if run["status"] != "complete":
            continue
        work = directory / run["id"]
        settings = tomllib.loads((work / "input.toml").read_text(encoding="utf8"))
        start = t_min if t_min is not None else settings.get("post", {}).get("auto_harvested_power_t_min")
        yield run["id"], harvested_power_report_lines(work, t_min=start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--t-min", type=float)
    args = parser.parse_args()
    for identifier, lines in reports(args.directory, args.t_min):
        print(identifier, *lines, sep="\n")


if __name__ == "__main__":
    main()
