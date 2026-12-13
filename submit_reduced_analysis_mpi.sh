#!/bin/bash
#SBATCH --job-name=REDUCED_IC_PLOTS
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=8G
#SBATCH --time=02:00:00
#SBATCH --output=reduced_ic_plots.%j.out
#SBATCH --error=reduced_ic_plots.%j.err
set -Eeuo pipefail
if [[ -n "${HIT_MODULE_SETUP:-}" ]]; then source "$HIT_MODULE_SETUP"; fi
REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
PYTHON="${HIT_PYTHON:-python3}"
[[ $# -ge 1 ]] || { echo 'Usage: sbatch [resources] submit_reduced_analysis_mpi.sh REDUCED.h5 [extra Python options]' >&2; exit 2; }
INPUT="$1"; shift
OUT="${HIT_ANALYSIS_OUTPUT:-${INPUT%.h5}_analysis_${SLURM_JOB_ID}}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export MPLCONFIGDIR="$(mktemp -d "${TMPDIR:-/tmp}/hit-mpi-pdf.XXXXXX")"
trap 'rm -rf -- "$MPLCONFIGDIR"' EXIT
ARGS=("$PYTHON" -u "$REPO/tools/mpi_analyze_reduced_ic.py" "$INPUT" --output "$OUT"
  --tile "${HIT_TILE:-32}" --workers "${SLURM_CPUS_PER_TASK:-1}" --bins "${HIT_PDF_BINS:-100}"
  --max-gib-per-rank "${HIT_FFT_GIB_PER_RANK:-8}" "$@")
case "${HIT_MPI_LAUNCHER:-srun}" in
  srun) srun --ntasks="${SLURM_NTASKS:-2}" "${ARGS[@]}" ;;
  mpiexec) mpiexec -n "${SLURM_NTASKS:-2}" "${ARGS[@]}" ;;
  *) echo 'HIT_MPI_LAUNCHER must be srun or mpiexec' >&2; exit 2 ;;
esac
