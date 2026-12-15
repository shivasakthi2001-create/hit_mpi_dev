#!/bin/bash
#SBATCH --job-name=PREPARE_IC_MPI
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --time=02:00:00
#SBATCH --output=prepare_ic_mpi.%j.out
#SBATCH --error=prepare_ic_mpi.%j.err
set -Eeuo pipefail
# Site-neutral: pass account/partition/nodes/tasks to sbatch. No module purge.
# An optional site file sets modules and the Python executable.
if [[ -n "${HIT_MODULE_SETUP:-}" ]]; then source "$HIT_MODULE_SETUP"; fi

REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
source "$REPO/scripts/mpi_ic_runtime.sh"
PYTHON="${HIT_PYTHON:-python3}"
[[ $# -ge 5 ]] || { echo 'Usage: sbatch [resources] submit_prepare_ic_mpi.sh NS NT U V W [extra Python options]' >&2; exit 2; }
NS="$1"; NT="$2"; U="$3"; V="$4"; W="$5"; shift 5
OUT="${HIT_IC_OUTPUT:-$REPO/initial-conditions/ISO${NT}_${HIT_SYMMETRY:-none}_${HIT_NORMALISATION:-none}_${SLURM_JOB_ID}.projected-reduced.h5}"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$PYTHON" -c 'import h5py,numpy; print("HDF5",h5py.version.hdf5_version,"MPI HDF5 not required: rank-zero writer")'
ARGS=("$PYTHON" -u "$REPO/tools/mpi_prepare_ic.py" "$NS" "$NT" "$U" "$V" "$W"
  --output "$OUT" --tile "${HIT_TILE:-16}"
  --reference-nss "${HIT_REFERENCE_NSS:?Set HIT_REFERENCE_NSS}"
  --reference-res "${HIT_REFERENCE_RES:?Set HIT_REFERENCE_RES}"
  --energy-in "${HIT_ENERGY_IN:-1.0}" --symmetry "${HIT_SYMMETRY:-none}"
  --normalisation "${HIT_NORMALISATION:-none}" "$@")
hit_launch_mpi "${ARGS[@]}"
if [[ "${HIT_UPDATE_RUN_CONF:-true}" == "true" ]]; then
  "$PYTHON" "$REPO/tools/select_mpi_ic.py" --repo "$REPO" --input "$OUT"
elif [[ "${HIT_UPDATE_RUN_CONF}" != "false" ]]; then
  echo 'HIT_UPDATE_RUN_CONF must be true or false' >&2
  exit 2
fi
