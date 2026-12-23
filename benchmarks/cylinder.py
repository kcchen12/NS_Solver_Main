"""Plan and run the stationary benchmark, one fresh process at a time."""
import argparse
from hashlib import sha256
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from uuid import uuid4

from src.backends.threading_config import AVAILABLE_CPUS, configure_thread_environment

COUNTS = (1, 2, 4, 8, 16, 32, 64, 128)
PARALLEL = ("pardiso", "amgcl")
METHODS = ("scipy", "geometric", "amg", *PARALLEL)


def plan(a):
    jobs = {}
    checks = {}

    def check(n, method, backend, f, p):
        key = f"{n}-{method}-{backend}-{f}-{p}"
        if key in checks:
            return key
        serial = f"{n}-scipy-numpy-1-1"
        against = {}
        if key != serial:
            against["flow" if method == "scipy" else "algorithm"] = check(n, "scipy", "numpy", 1, 1)
        if max(f, p) > 1:
            against["threads"] = check(n, method, backend, 1, 1)
        checks[key] = dict(n=n, method=method, backend=backend, flow=f, pressure=p,
                           mode="check", serial=serial, against=against)
        return key

    def add(n, method, mode, t, f, p, backend="omp"):
        gate = check(n, method, backend, f, p)
        for rep in range(1, a.repeats+1):
            jobs[f"{mode}-{gate}-{rep}"] = {**checks[gate], "mode": mode,
                                             "gate": gate, "t": t, "rep": rep}

    for t in a.threads:
        weak = a.study == "weak"
        # The mirrored far field requires an even number of y cells.
        n = 2 * round(a.base * math.sqrt(t) / 2) if weak else a.grid
        add(n, "scipy", "serial", 1, 1, 1, "numpy")
        if not weak:
            add(n, "scipy", "pressure", 1, 1, 1, "numpy")
        for m in dict.fromkeys(["scipy", *a.methods]):
            p = t if m in PARALLEL else 1
            add(n, m, "weak" if weak else "coupled", t, t, p)
            if not weak and (t == 1 or m in PARALLEL):
                if m != "scipy":
                    add(n, m, "pressure", p, 1, p, "numpy")
                if m in PARALLEL:
                    add(n, m, "fixed", t, 1, p)
    return {**checks, **jobs}


def output(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "absent"


def hardware():
    cpu = platform.processor()
    if Path("/proc/cpuinfo").exists():
        cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                    if line.startswith("model name")), cpu)
    return dict(host=platform.node(), cpu=cpu, allocated=int(os.getenv("SLURM_CPUS_PER_TASK", AVAILABLE_CPUS)),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                environment={k: v for k, v in os.environ.items() if k.startswith(
                    ("OMP_", "MKL_", "OPENBLAS_", "SLURM_CPU", "SLURM_JOB_", "SLURM_ARRAY_", "NS_MKL"))})


def digest(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def manifest(a, hw):
    config = {k: v for k, v in vars(a).items() if k not in ("out", "resume", "checks_only")}
    config.update(case=json.loads(Path("benchmarks/stationary.json").read_text()),
                  commit=output("git", "rev-parse", "HEAD"), status=output("git", "status", "--porcelain"),
                  cpu=hw["cpu"], allocated=hw["allocated"], python=sys.version,
                  compiler=output(os.getenv("CC", "gcc"), "--version"),
                  cxx=output(os.getenv("CXX", "g++"), "--version"),
                  packages={k: version(k) for k in ("numpy", "scipy", "pyamg", "mkl", "matplotlib")})
    config["dirty"] = bool(config["status"])
    config["case_hash"] = digest(config["case"])
    sources = [p for folder in ("benchmarks", "experiments", "src") for p in Path(folder).rglob("*")
               if p.suffix in (".py", ".c", ".cpp")]
    config["source_hash"] = digest({str(p): sha256(p.read_bytes()).hexdigest() for p in sources})
    for name, path in (("amgcl", a.library), ("openmp", os.getenv("NS_OPENMP_LIBRARY",
                        "src/_openmp_native." + ("dll" if os.name == "nt" else "so")))):
        config[name] = sha256(Path(path).read_bytes()).hexdigest() if path and Path(path).is_file() else None
    # Build paths are unique per allocation. Compare binary contents on resume.
    config.pop("library")
    return dict(config=config, hash=digest(config), jobs=plan(a))


def save(path, item):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(item, indent=2, allow_nan=False))
    tmp.replace(path)


def execute(a, root, data, hw):
    done = {}
    rejected = set()
    for key, job in data["jobs"].items():
        check = job["mode"] == "check"
        if a.checks_only and not check:
            break
        marker = root / (key + ".json")
        if marker.exists():
            old = json.loads(marker.read_text())
            if old["status"] == "ok" and (root / old["path"] / "result.json").exists():
                done[key] = old["path"]
                continue
        deps = list(job["against"].values()) if check else [job["gate"]]
        if any(k not in done or (k in rejected and (not check or k == job["serial"])) for k in deps):
            save(marker, dict(status="blocked", dependencies=deps))
            continue
        dest = root / (key + "-" + uuid4().hex[:10])
        dest.mkdir()
        spec = dict(data["config"], **job, hardware=hw, config_hash=data["hash"], library=a.library)
        spec["serial"] = done.get(job["serial"])
        spec["against"] = {label: done[k] for label, k in job["against"].items()}
        threads = str(max(job["flow"], job["pressure"]))
        spec["omp_threads"] = threads
        save(dest / "spec.json", spec)
        env = dict(os.environ, OMP_NUM_THREADS=threads, OMP_THREAD_LIMIT=threads)
        print(key, flush=True)
        if job["method"] == "amgcl" and not data["config"]["amgcl"]:
            save(marker, dict(path=dest.name, status="unavailable", reason="missing AMGCL library"))
            continue
        with (dest / "worker.log").open("w") as log:
            result = subprocess.run([sys.executable, "-m", "benchmarks.cylinder_worker", str(dest)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
        record = dict(path=dest.name, status="ok")
        if result.returncode:
            log = (dest / "worker.log").read_text(errors="replace")
            unavailable = any(x in log for x in ("Unavailable", "ModuleNotFoundError", "cannot load",
                                                 "cannot open shared object", "Could not find module"))
            failure = "unconverged" if "did not converge" in log else "failed"
            record.update(status="unavailable" if unavailable else failure, reason=log[-800:])
        elif check:
            r = json.loads((dest / "result.json").read_text())
            record["exact"] = all(e["exact"] for e in r["errors"])
            if (max(*r["residuals"], r["common_residual"]) > 5e-10 or
                    not all(e[a.accept] for e in r["errors"])):
                record["status"] = "accuracy_failed"
        save(marker, record)
        if record["status"] in ("ok", "accuracy_failed"):
            done[key] = dest.name
        if record["status"] != "ok":
            rejected.add(key)
            print(record["status"], dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["smoke", "pilot", "strong", "weak"])
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checks-only", action="store_true")
    parser.add_argument("--accept", choices=["exact", "numerical"], default="exact")
    parser.add_argument("--library", default=os.getenv("NS_AMGCL_LIBRARY"))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--threads", type=int, nargs="+", choices=COUNTS)
    parser.add_argument("--base", type=int, default=64)
    parser.add_argument("--check-steps", type=int, default=5)
    for key in ("grid", "warmup", "steps", "repeats"):
        parser.add_argument("--" + key, type=int)
    a = parser.parse_args()
    smoke = a.study == "smoke"
    if not smoke and (not os.getenv("SLURM_JOB_ID") or not os.getenv("SLURM_CPUS_PER_TASK")
                      or not os.getenv("SLURM_STEP_ID", "").isdigit()
                      or int(os.getenv("SLURM_JOB_NUM_NODES", 1)) != 1
                      or int(os.getenv("SLURM_NTASKS", 1)) != 1):
        parser.error("use a single-task srun compute step")
    configure_thread_environment(pardiso=True)
    hw = hardware()
    limit = min(hw["allocated"], AVAILABLE_CPUS, 2 if smoke else 128)
    a.threads = sorted(set([1, *(a.threads or [t for t in COUNTS if t <= limit])]))
    defaults = (64, 1, 2, 1) if smoke else (512, 100, 100, 3)
    for name, value in zip(("grid", "warmup", "steps", "repeats"), defaults):
        if getattr(a, name) is None:
            setattr(a, name, value)
    if (max(a.threads) > limit or min(a.steps, a.repeats) < 1 or a.warmup < 0
            or a.check_steps < 2 or min(a.grid, a.base) < 32 or a.grid % 2 or a.base % 2
            or (a.study == "pilot" and not a.warmup)):
        parser.error("invalid grid, lengths or CPU budget")
    if smoke and (a.grid > 128 or max(a.steps, a.warmup, a.check_steps) > 12 or a.repeats > 3):
        parser.error("smoke runs are limited to small functional checks")
    root = a.out or Path("output/cylinder") / uuid4().hex
    print(root, flush=True)
    data = manifest(a, hw)
    if a.resume:
        if json.loads((root / "manifest.json").read_text()) != data:
            parser.error("resume configuration, source, or hardware mismatch")
    else:
        root.mkdir(parents=True, exist_ok=False)
        save(root / "manifest.json", data)
    lock = root / ".running"
    lock.mkdir()
    try:
        execute(a, root, data, hw)
        from benchmarks.cylinder_report import report
        # Completed jobs are determined from markers and raw results only.
        # Refresh existing plots after resuming an already analyzed study.
        refresh = a.resume and any((root / "reports").glob("*.png"))
        reports = report(root, plots=refresh)
        print(f"Reports written to {reports}", flush=True)
        for key, job in data["jobs"].items():
            if job["method"] == "scipy" and (job["mode"] == "check" or not a.checks_only):
                status = json.loads((root / (key + ".json")).read_text())["status"]
                if status not in ("ok", "unavailable") or (status == "unavailable" and job["backend"] == "numpy"):
                    raise SystemExit(f"SciPy reference or flow check failed, inspect {reports / 'status.csv'}")
    finally:
        lock.rmdir()


if __name__ == "__main__":
    main()
