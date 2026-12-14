"""Compare cached SciPy and PARDISO with the same grid, inputs, and flow threads."""

import argparse
from collections import defaultdict
import csv
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from benchmark_openmp import CASES, parse_grid
from src.backends.threading_config import AVAILABLE_CPUS, configure_thread_environment


def run(args):
    args.outdir.mkdir(parents=True, exist_ok=False)
    rows = []
    env = {**os.environ, "OMP_NUM_THREADS": str(args.flow_threads)}
    configurations = [("scipy", 1), *(("pardiso", n) for n in args.threads)]
    worker = str(Path(__file__).with_name("benchmark_openmp.py").resolve())
    with TemporaryDirectory(dir=args.outdir, prefix="references-") as temp:
        for case in args.cases:
            for nx, ny in args.grids:
                reference = str(Path(temp) / f"{case}-{nx}x{ny}.npz")
                for repeat in range(1, args.repeats + 1):
                    for backend, threads in configurations:
                        print(f"{case} {nx}x{ny} {backend} {threads} pressure threads "
                              f"repeat {repeat}/{args.repeats}", flush=True)
                        spec = dict(nx=nx, ny=ny, case=case, backend=args.flow_backend,
                                    threads=args.flow_threads, pressure_backend=backend,
                                    pressure_threads=threads, steps=args.steps, warmup=args.warmup,
                                    reference=reference, save_reference=backend == "scipy" and repeat == 1)
                        result = subprocess.run([sys.executable, "-B", worker, "--worker", json.dumps(spec)],
                                                env=env, check=True, text=True, stdout=subprocess.PIPE)
                        row = dict(case=case, nx=nx, ny=ny, steps=args.steps, repeat=repeat,
                                   flow_backend=args.flow_backend, flow_threads=args.flow_threads,
                                   **json.loads(result.stdout))
                        rows.append(row)
                        with (args.outdir / "samples.jsonl").open("a", encoding="utf-8") as output:
                            output.write(json.dumps(row) + "\n")

    groups = defaultdict(list)
    for row in rows:
        groups[row["case"], row["nx"], row["ny"], row["pressure_backend"],
               row["pressure_threads"]].append(row)

    def median_time(key, field):
        return median(row[field] for row in groups[key])

    for row in rows:
        key = (row["case"], row["nx"], row["ny"])
        team = row["pressure_threads"]
        for name, field in (("pressure", "pressure_solve_s"), ("simulation", "simulation_s")):
            elapsed = row[field]
            row[f"{name}_speedup_vs_scipy"] = median_time((*key, "scipy", 1), field) / elapsed
            if row["pressure_backend"] == "pardiso":
                speedup = median_time((*key, "pardiso", 1), field) / elapsed
                row[f"{name}_speedup_vs_pardiso_1t"] = speedup
                row[f"{name}_parallel_efficiency"] = speedup / team
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (args.outdir / "pressure_scaling.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    metadata = dict(platform=platform.platform(), processor=platform.processor(), cpus=AVAILABLE_CPUS,
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    arguments=sys.argv[1:],
                    environment={key: value for key, value in env.items()
                                 if key.startswith(("OMP_", "MKL_", "KMP_", "GOMP_", "NS_MKL_", "SLURM_JOB"))})
    (args.outdir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grids", type=parse_grid, nargs="+", default=[(256, 512), (512, 1024)])
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--cases", choices=CASES, nargs="+", default=["stationary", "translating"])
    parser.add_argument("--flow-backend", choices=("numpy", "full"), default="full")
    parser.add_argument("--flow-threads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--outdir", type=Path, default=Path("output/pressure_benchmark"))
    args = parser.parse_args()
    if min(*args.threads, args.flow_threads, args.steps, args.repeats) < 1 or args.warmup < 0:
        parser.error("thread and run counts must be positive, and warmup nonnegative")
    if args.flow_backend == "numpy":
        args.flow_threads = 1
    if AVAILABLE_CPUS is not None and max(*args.threads, args.flow_threads) > AVAILABLE_CPUS:
        parser.error(f"requested threads exceed the {AVAILABLE_CPUS} available CPUs")
    args.threads = sorted(set(args.threads) | {1})
    configure_thread_environment(pardiso=True)
    run(args)


if __name__ == "__main__":
    main()
