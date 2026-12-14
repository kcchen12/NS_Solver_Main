#!/usr/bin/env bash
#SBATCH --job-name=ns-openmp-bench
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=100
#SBATCH --hint=nomultithread
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=ns-openmp-bench-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
job_kind=benchmarks
source hpc/sol_openmp_env.sh

counts=()
for threads in 1 2 4 8 16 32 64 100; do
    if ((threads <= SLURM_CPUS_PER_TASK)); then
        counts+=("$threads")
    fi
done
if [[ ${1:-} == --pressure-benchmark ]]; then
    shift
    flow_threads=$((SLURM_CPUS_PER_TASK < 4 ? SLURM_CPUS_PER_TASK : 4))
    "${single_task[@]}" "$python_cmd" -m benchmarks.pressure --threads "${counts[@]}" \
        --flow-threads "$flow_threads" --outdir "$run_root/pressure-benchmark" "$@"
    exit
fi
"${single_task[@]}" "$python_cmd" -m benchmarks.openmp --threads "${counts[@]}" \
    --outdir "$run_root/benchmark" "$@"
