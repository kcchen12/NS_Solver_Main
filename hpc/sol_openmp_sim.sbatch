#!/usr/bin/env bash
#SBATCH --job-name=ns-openmp
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=ns-openmp-sim-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
job_kind=runs
source hpc/sol_openmp_env.sh

"${single_task[@]}" "$python_cmd" main.py --backend openmp --outdir "$run_root/snapshots" \
    --results-dir "$run_root/results" "$@"
