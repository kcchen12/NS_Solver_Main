#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --hint=nomultithread
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from repository root}"
study=${1:?study required}
shift
job_kind=cylinder
id="${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-0}-$SLURM_JOB_ID"
export NS_RUN_ROOT="${NS_CYL_ROOT:?set scratch root}/build/$id"
source hpc/sol_openmp_env.sh
export MPLBACKEND=Agg
if [[ -n ${AMGCL_HEADERS:-} && -z ${NS_AMGCL_LIBRARY:-} ]]; then
    export NS_AMGCL_LIBRARY="$run_root/amgcl.so"
    "${CXX:-g++}" -std=c++17 -O3 -ffp-contract=off -fopenmp -shared -fPIC \
        -I"$AMGCL_HEADERS" experiments/amgcl_pressure.cpp -o "$NS_AMGCL_LIBRARY"
fi
target="${NS_CYL_ROOT}/$study-$id"
"${single_task[@]}" "$python_cmd" -m benchmarks.cylinder "$study" --out "$target" "$@"
