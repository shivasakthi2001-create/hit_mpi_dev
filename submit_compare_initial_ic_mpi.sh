#!/bin/bash
#SBATCH --job-name=COMPARE_IC_MPI
#SBATCH --nodes=2
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=16G
#SBATCH --time=04:00:00
#SBATCH --output=compare_ic_mpi.%j.out
#SBATCH --error=compare_ic_mpi.%j.err
set -Eeuo pipefail
if [[ -n "${HIT_MODULE_SETUP:-}" ]]; then source "$HIT_MODULE_SETUP"; fi
REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
source "$REPO/scripts/mpi_ic_runtime.sh"
PYTHON="${HIT_PYTHON:-python3}"
[[ $# -eq 6 ]] || { echo 'Usage: submit_compare_initial_ic_mpi.sh NS NT U V W REDUCED.h5' >&2; exit 2; }
NS="$1"; NT="$2"; U="$3"; V="$4"; W="$5"; REDUCED="$6"
OUT="${HIT_ANALYSIS_OUTPUT:-${REDUCED%.h5}_legacy_comparison_${SLURM_JOB_ID}}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d "${TMPDIR:-/tmp}/hit-mpi-ic-compare.XXXXXX")"
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
hit_launch_mpi "$PYTHON" -u "$REPO/tools/mpi_compare_initial_conditions.py" \
  --source-n "$NS" --target-n "$NT" --source "$U" "$V" "$W" \
  --reduced "$REDUCED" --output "$OUT" --bins "${HIT_PDF_BINS:-100}" \
  --workers "${SLURM_CPUS_PER_TASK:-1}" --max-gib-per-rank "${HIT_COMPARE_GIB_PER_RANK:-24}"
