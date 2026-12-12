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
source scripts/sol_openmp_env.sh

counts=()
for threads in 1 2 4 8 16 32 64 100; do
    if ((threads <= SLURM_CPUS_PER_TASK)); then
        counts+=("$threads")
    fi
done
"${single_task[@]}" "$python_cmd" benchmark_openmp.py --threads "${counts[@]}" \
    --outdir "$run_root/benchmark" "$@"
