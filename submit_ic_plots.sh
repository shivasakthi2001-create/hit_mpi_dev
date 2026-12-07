#!/bin/bash
#SBATCH --job-name=IC_PLOTS
#SBATCH --account=special00006
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --time=01:00:00
#SBATCH --output=ic_plots.%j.out
#SBATCH --error=ic_plots.%j.err
set -euo pipefail
[[ $# == 1 ]] || { echo 'Usage: sbatch submit_ic_plots.sh CASE_DIRECTORY' >&2; exit 2; }
REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
export HIT_IC_CASE="$(cd "$1" && pwd)"
export HIT_IC_MATLAB_ROOT="$REPO/tools/matlab/iccheck"
[[ -f "$HIT_IC_CASE/resize_validation.json" ]] || { echo 'Missing resize validation report' >&2; exit 2; }
# Load your site MATLAB module before submission, or set an absolute executable.
MATLAB="${HIT_MATLAB:-matlab}"
command -v "$MATLAB" >/dev/null
"$MATLAB" -batch "addpath(getenv('HIT_IC_MATLAB_ROOT')); run_prepared_ic(getenv('HIT_IC_CASE'));"
