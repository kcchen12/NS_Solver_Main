#!/usr/bin/env bash
# Run from the repository root. Put extra sbatch options in front of the
# batch file when submitting manually, or use the environment overrides.
set -euo pipefail
study=${1:?choose smoke, pilot, strong or weak}
shift
case "$study" in
    smoke)  cpus=2;   memory=8G;  wall=00:20:00 ;;
    pilot)  cpus=8;   memory=32G; wall=04:00:00 ;;
    strong|weak) cpus=128; memory=0; wall=04:00:00 ;;
    *) exit 2 ;;
esac
export NS_CYL_ROOT=${NS_CYL_ROOT:-/scratch/$USER/ns-cylinder}
mkdir -p "$NS_CYL_ROOT/logs"
sbatch --job-name="cyl-$study" --cpus-per-task="${CPUS:-$cpus}" \
    --constraint="${CPU_FEATURE:-zen3}" --mem="${MEM:-$memory}" --time="${WALL:-$wall}" \
    --output="$NS_CYL_ROOT/logs/$study-%A-%a-%j.log" \
    hpc/cylinder.sbatch "$study" "$@"
