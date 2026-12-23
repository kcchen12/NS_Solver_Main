"""Run a Cartesian product of TOML inputs, retaining an atomic study manifest."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from src.configuration import case_path, flatten, merge, read_toml, tomllib, write_toml

ROOT = Path(__file__).resolve().parents[1]


def set_parameter(document, key, value):
    parts = key.split(".")
    table = document
    if parts[0] == "bodies" and len(parts) == 4:
        _, role, *parts = parts
        table = next((body for body in document.get("bodies", []) if body["role"] == role), None)
        if table is None:
            raise ValueError(f"missing body for {key}")
    if len(parts) != 2 or parts[0] == "bodies":
        raise ValueError(f"expected table.field or bodies.role.table.field, got {key}")
    table.setdefault(parts[0], {})[parts[1]] = value


def expand(path):
    with path.open("rb") as stream:
        settings = tomllib.load(stream)
    if settings.keys() - {"cases", "sweep", "override"}:
        raise ValueError("study accepts cases, sweep and override only")
    cases = settings.get("cases")
    if not isinstance(cases, list) or not cases or not all(isinstance(c, str) for c in cases):
        raise ValueError("cases must be a nonempty list of case IDs")
    if not isinstance(settings.get("override", {}), dict):
        raise ValueError("override must be a table")
    sweep = settings.get("sweep", {})
    if not isinstance(sweep, dict) or any(not isinstance(v, list) or not v for v in sweep.values()):
        raise ValueError('use quoted keys and nonempty arrays in [sweep]')
    defaults = read_toml(ROOT / "configs/defaults.toml")
    seen = set()
    for case in cases:
        base = merge(defaults, read_toml(case_path(ROOT, case)))
        base = merge(base, settings.get("override", {}))
        for combination in itertools.product(*sweep.values()):
            parameters = dict(zip(sweep, combination))
            document = deepcopy(base)
            for key, value in parameters.items():
                set_parameter(document, key, value)
            flatten(document)
            digest = hashlib.sha256(json.dumps([case, document], sort_keys=True).encode()).hexdigest()
            identifier = case.replace("/", "-") + "-" + digest[:16]
            if identifier in seen:
                raise ValueError(f"duplicate study run {identifier}")
            seen.add(identifier)
            yield {"id": identifier, "case": case, "parameters": parameters,
                   "sha256": digest}, document


def save_manifest(path, manifest):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
    temp.replace(path)


@contextmanager
def study_lock(path):
    """OS locks are automatically released even if the launcher is killed."""
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(path, directory, resume=False):
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with study_lock(directory / ".study.lock"):
        return run_plans(path, directory, resume)


def run_plans(path, directory, resume):
    plans = list(expand(path))
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if not resume:
            raise ValueError("study exists, use --resume or a new output directory")
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        if [(run["id"], run["sha256"]) for run in manifest["runs"]] != [
                (info["id"], info["sha256"]) for info, _ in plans]:
            raise ValueError("study inputs changed, use a new output directory")
    else:
        if any(p.name != ".study.lock" for p in directory.iterdir()):
            raise ValueError("choose an empty study directory")
        manifest = {"study": str(path.resolve()), "runs": [
            dict(info, status="pending", attempts=[]) for info, _ in plans]}
        save_manifest(manifest_path, manifest)

    for run, (_, document) in zip(manifest["runs"], plans):
        work = directory / run["id"]
        if run["status"] == "complete":
            continue
        work.mkdir(exist_ok=True)
        config = work / "input.toml"
        write_toml(config, document)
        command = [sys.executable, "-u", str(ROOT / "main.py"), "--config", str(config),
                   "--outdir", str(work), "--results-dir", str(work / "reports"),
                   "--restart-interpolation-outdir", str(work / "restart")]
        if resume and any(work.glob("snap_*.npz")):
            from src.solver.checkpoints import _latest_snapshot_path
            import numpy as np

            checkpoint = _latest_snapshot_path(work)
            if checkpoint:
                with np.load(checkpoint, allow_pickle=False) as fields:
                    time = float(fields["t"])
                # The child may have finished just before the launcher was interrupted.
                if time >= document["time"]["t_end"] - 1e-12 and any(
                    json.loads(path.read_text(encoding="utf8"))["status"] == "complete"
                    for path in work.glob("run*.json")
                ):
                    run["status"] = "complete"
                    save_manifest(manifest_path, manifest)
                    continue
                command.extend(["--resume-from", checkpoint, "--resume-latest", "false"])
        attempt = {"command": command, "started": datetime.now(timezone.utc).isoformat()}
        run["attempts"].append(attempt)
        run["status"] = "running"
        save_manifest(manifest_path, manifest)
        print(run["id"], flush=True)
        with (work / "execution.log").open("a", encoding="utf8") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        attempt.update(returncode=result.returncode, ended=datetime.now(timezone.utc).isoformat())
        run["status"] = "complete" if result.returncode == 0 else "failed"
        save_manifest(manifest_path, manifest)
        if result.returncode:
            raise RuntimeError(f"{run['id']} failed, see {work / 'execution.log'}")
    if plans and all(any(body.get("geometry", {}).get("airfoil_profile") == "closed"
                         for body in doc.get("bodies", [])) for _, doc in plans):
        from analysis.studies.naca import summarize
        summarize(directory, plans)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--outdir", type=Path)
    parser.add_argument("--resume", action="store_true")
    options = parser.parse_args()
    directory = options.outdir or ROOT / "output/studies" / options.study.stem
    try:
        execute(options.study, directory, options.resume)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
