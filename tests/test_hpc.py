"""Exercise the Slurm scripts under Bash using local shell functions."""

from pathlib import Path
import os
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
GIT_BASH = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Git/bin/bash.exe"
BASH = str(GIT_BASH) if os.name == "nt" and GIT_BASH.exists() else shutil.which("bash")


@pytest.mark.skipif(not BASH, reason="Bash required for the Slurm script checks")
@pytest.mark.parametrize("job, flags, expected", [
    ("validate", [], "scripts/validate_naca0012.py --full --backend openmp --threads 6"),
    ("cylinder", ["pilot", "--steps", "2"], "-m benchmarks.cylinder pilot --out"),
    ("sim", ["--case", "reference"], "main.py --backend openmp"),
    ("bench", ["--steps", "2"], "-m benchmarks.openmp --threads 1 2 4"),
    ("bench", ["--pressure-benchmark", "--steps", "2"],
     "-m benchmarks.pressure --threads 1 2 4 --flow-threads 4"),
])
def test_slurm_launch(tmp_path, job, flags, expected):
    script = f"hpc/sol_openmp_{job}.sbatch"
    if job == "validate":
        script = "hpc/sol_naca0012_validate.sbatch"
    if job == "cylinder":
        script = "hpc/cylinder.sbatch"
    for target in [script, "hpc/sol_openmp_env.sh", "hpc/cylinder.sh", "hpc/check_amgcl.sh"]:
        subprocess.run([BASH, "-n", target], cwd=ROOT, check=True)
    commands = """
        set -eu
        module() { echo "module $*"; }
        mock_python() { echo "build $*"; }
        srun() { echo "launch $* | $OMP_NUM_THREADS $OMP_THREAD_LIMIT $MKL_NUM_THREADS"; }
        export SLURM_JOB_ID=999 SLURM_CPUS_PER_TASK=6 SLURM_SUBMIT_DIR="$PWD"
        export NS_COMPILER_MODULE=gcc/mock NS_PYTHON=mock_python NS_BUILD_OPENMP=1
        export NS_RUN_ROOT="$1" NS_CYL_ROOT="$1"
        shift
        source "$@"
    """
    result = subprocess.run([BASH, "-c", commands, "check", tmp_path.as_posix(), script, *flags],
                            cwd=ROOT, text=True, check=True, capture_output=True)
    assert "module load gcc/mock" in result.stdout
    assert "build -m tools.build_openmp --output" in result.stdout
    assert "launch --nodes=1 --ntasks=1 --cpus-per-task=6 --cpu-bind=cores mock_python" in result.stdout
    assert expected in result.stdout
    assert result.stdout.strip().endswith(" ".join(flags[-2:]) + " | 6 6 1")


@pytest.mark.skipif(not BASH, reason="Bash required for Slurm checks")
@pytest.mark.parametrize("study,cpus", [("smoke", 2), ("pilot", 8), ("strong", 128), ("weak", 128)])
def test_cylinder_submission(tmp_path, study, cpus):
    commands = """
        unset CPUS MEM WALL CPU_FEATURE
        export NS_CYL_ROOT="$1"
        sbatch() { echo "$*"; }
        source hpc/cylinder.sh "$2" --accept numerical
    """
    result = subprocess.run([BASH, "-c", commands, "check", tmp_path.as_posix(), study],
                            cwd=ROOT, text=True, check=True, capture_output=True)
    assert f"--cpus-per-task={cpus} " in result.stdout
    assert "%A-%a-%j.log" in result.stdout
    assert result.stdout.strip().endswith(f"hpc/cylinder.sbatch {study} --accept numerical")
