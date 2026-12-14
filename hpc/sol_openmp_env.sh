# Source from a single-node Slurm script after changing to the repository.
: "${SLURM_JOB_ID:?submit with sbatch}"
: "${SLURM_CPUS_PER_TASK:?request CPUs with sbatch --cpus-per-task}"

if [[ -n ${NS_COMPILER_MODULE:-} ]]; then
    module load "$NS_COMPILER_MODULE"
fi

python_cmd=${NS_PYTHON:-python}
run_root=${NS_RUN_ROOT:-"$PWD/output/${job_kind}/sol-openmp-$SLURM_JOB_ID"}
mkdir -p "$run_root"
run_root=$(cd "$run_root" && pwd)

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OMP_THREAD_LIMIT=$SLURM_CPUS_PER_TASK
export OMP_PLACES=${OMP_PLACES:-cores}
export OMP_PROC_BIND=${OMP_PROC_BIND:-spread}
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}
export OMP_DYNAMIC=FALSE OMP_MAX_ACTIVE_LEVELS=1
export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 GOTO_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

if [[ ${NS_BUILD_OPENMP:-1} == 1 ]]; then
    export NS_OPENMP_LIBRARY="$run_root/_openmp_native.so"
    "$python_cmd" -m tools.build_openmp --output "$NS_OPENMP_LIBRARY"
else
    export NS_OPENMP_LIBRARY=${NS_OPENMP_LIBRARY:-"$PWD/src/_openmp_native.so"}
    if [[ ! -f "$NS_OPENMP_LIBRARY" ]]; then
        printf 'OpenMP library not found at %s\n' "$NS_OPENMP_LIBRARY" >&2
        exit 1
    fi
fi

single_task=(srun --nodes=1 --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores)
