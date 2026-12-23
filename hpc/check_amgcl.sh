#!/usr/bin/env bash
# Run inside one two-core srun step from the stationary study checkout.
set -euo pipefail
: "${NS_CYL_ROOT:?set a new scratch campaign directory}"
: "${AMGCL_HEADERS:?set AMGCL_HEADERS to the pinned source checkout}"
[[ ${SLURM_STEP_ID:-} =~ ^[0-9]+$ && ${SLURM_CPUS_PER_TASK:-0} -ge 2 ]] || exit 2
[[ -f "$AMGCL_HEADERS/amgcl/amg.hpp" ]] || exit 2
py=${NS_PYTHON:-python}
mkdir "$NS_CYL_ROOT/build-check"
export NS_OPENMP_LIBRARY="$NS_CYL_ROOT/build-check/flow.so"
export NS_AMGCL_LIBRARY="$NS_CYL_ROOT/build-check/amgcl.so"
export OMP_PROC_BIND=spread OMP_PLACES=cores OMP_NUM_THREADS=2 OMP_THREAD_LIMIT=2
export OMP_WAIT_POLICY=PASSIVE OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1
"${CXX:-g++}" --version
"${CXX:-g++}" -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC \
    -I"$AMGCL_HEADERS" experiments/amgcl_pressure.cpp -o "$NS_AMGCL_LIBRARY"
"$py" -m tools.build_openmp --output "$NS_OPENMP_LIBRARY"
"$py" -m benchmarks.cylinder smoke --methods amgcl --accept numerical --threads 1 2 \
    --out "$NS_CYL_ROOT/amgcl-check"
"$py" - "$NS_CYL_ROOT/amgcl-check/reports/status.csv" <<'PY'
import csv
import sys
with open(sys.argv[1], newline="") as f:
    rows = list(csv.DictReader(f))
bad = [(r["id"], r["status"]) for r in rows if r["status"] != "ok"]
coverage = {(r["mode"], int(r["pressure"])) for r in rows if r["method"] == "amgcl"}
expected = {(m,t) for m in ("check", "pressure", "fixed", "coupled") for t in (1,2)}
if bad or expected - coverage:
    raise SystemExit(f"Smoke failed {bad}, missing {expected - coverage}")
print("AMGCL numerical smoke passed at one and two threads")
PY
