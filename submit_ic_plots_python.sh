#!/bin/bash
#SBATCH --job-name=IC_PLOTS_PYTHON
#SBATCH --account=special00006
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --time=02:00:00
#SBATCH --output=ic_python_plots.%j.out
#SBATCH --error=ic_python_plots.%j.err
set -Eeuo pipefail
trap 'rc=$?; echo "ERROR: line $LINENO: $BASH_COMMAND (exit $rc)" >&2' ERR
if [[ $# -lt 1 ]]; then echo 'Usage: sbatch submit_ic_plots_python.sh CASE_DIRECTORY [--bins 100] [--sources U V W]' >&2; exit 2; fi
REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
CASE="$(cd "$1" && pwd)"; shift
[[ -f "$CASE/resize_validation.json" ]] || { echo "Missing resize_validation.json in $CASE" >&2; exit 2; }
PYTHON="${HIT_PYTHON:-python3}"
command -v "$PYTHON" >/dev/null || { echo "Python not found: $PYTHON" >&2; exit 2; }
export MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d "${TMPDIR:-/tmp}/hit-mpl.XXXXXX")"
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
# One process; SciPy inverse FFT uses allocated CPU threads. Avoid BLAS oversubscription.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" -c 'import numpy, scipy, h5py, matplotlib; matplotlib.use("Agg"); print("Python plotting dependencies OK", flush=True)'
"$PYTHON" -u "$REPO/tools/plot_initial_conditions.py" "$CASE" --workers "${SLURM_CPUS_PER_TASK:-1}" "$@"
