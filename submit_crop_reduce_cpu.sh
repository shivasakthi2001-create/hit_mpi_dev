#!/bin/bash
#SBATCH --job-name=CPU_CROP_REDUCE_IC
#SBATCH --account=special00006
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --time=01:00:00
#SBATCH --output=cpu_crop_reduce.%j.out
#SBATCH --error=cpu_crop_reduce.%j.err
set -euo pipefail
REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
export HIT_RESIZE_BACKEND=cpu
export HIT_REDUCTION_BACKEND=cpu
export HIT_RESIZE_WORKERS="${HIT_RESIZE_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}"
# Invoking with bash ignores the GPU SBATCH directives in the shared script.
exec bash "$REPO/submit_crop_reduce.sh" "$@"
