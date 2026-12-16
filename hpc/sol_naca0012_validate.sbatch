#!/usr/bin/env bash
#SBATCH --job-name=ns-naca-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --hint=nomultithread
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=ns-naca-check-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
job_kind=naca0012-validation
source hpc/sol_openmp_env.sh
export NS_REQUIRE_OPENMP=1
"${single_task[@]}" "$python_cmd" scripts/validate_naca0012.py --full \
    --backend openmp --threads "$SLURM_CPUS_PER_TASK"
