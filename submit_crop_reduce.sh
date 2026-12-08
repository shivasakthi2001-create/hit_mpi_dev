#!/bin/bash
#SBATCH --job-name=CROP_REDUCE_IC
#SBATCH --account=special00006
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --gres=gpu:1
#SBATCH --constraint=nvd
#SBATCH --time=01:00:00
#SBATCH --output=crop_reduce.%j.out
#SBATCH --error=crop_reduce.%j.err
set -Eeuo pipefail
trap 'rc=$?; echo "ERROR: line $LINENO: $BASH_COMMAND (exit $rc)" >&2' ERR
# Submit from dev repo root, or set HIT_REPO explicitly (Slurm copies this script).
REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
if [[ $# -lt 6 ]]; then
    echo "Usage: sbatch submit_crop_reduce.sh NS NT auto|TARGET_RES inputU inputV inputW [--reference-nss N --reference-res R]" >&2
    exit 2
fi
NS="$1"; NT="$2"; RES_VALUE="$3"
INPUTS=("$4" "$5" "$6"); shift 6
BACKEND="${HIT_RESIZE_BACKEND:-cpu}"
REDUCTION="${HIT_REDUCTION_BACKEND:-gpu}"
case "$REDUCTION" in cpu|gpu) ;; *) echo 'HIT_REDUCTION_BACKEND must be cpu or gpu' >&2; exit 2;; esac
CPU_WORKERS="${HIT_RESIZE_WORKERS:-1}"
[[ "$CPU_WORKERS" =~ ^[1-9][0-9]*$ ]] || { echo "HIT_RESIZE_WORKERS must be a positive integer" >&2; exit 2; }
(( CPU_WORKERS <= ${SLURM_CPUS_PER_TASK:-4} )) || { echo "HIT_RESIZE_WORKERS exceeds CPUs per task" >&2; exit 2; }
case "$BACKEND" in cpu|cuda) ;; *) echo 'HIT_RESIZE_BACKEND must be cpu or cuda' >&2; exit 2;; esac
SYMMETRY="${HIT_SYMMETRY:-none}"
NORMALISATION="${HIT_NORMALISATION:-none}"
case "$SYMMETRY" in none|x|y|z|xy|xz|yz|xyz|cubic) ;; *) echo 'Invalid HIT_SYMMETRY' >&2; exit 2;; esac
case "$NORMALISATION" in none|common) ;; *) echo 'Invalid HIT_NORMALISATION' >&2; exit 2;; esac
if [[ "$SYMMETRY" == none && "$NORMALISATION" != none ]]; then echo 'Normalization needs a symmetry selection' >&2; exit 2; fi
cd "$REPO"
if [[ "$BACKEND" == cpu && "$REDUCTION" == cpu ]]; then
    # Pure NumPy/h5py path: no CUDA/MPI build or module purge.
    if [[ -n "${HIT_MODULE_SETUP:-}" ]]; then source "$HIT_MODULE_SETUP"; fi
    HIT_PYTHON="${HIT_PYTHON:-python3}"
    "$HIT_PYTHON" -c 'import numpy, h5py'
else
    source "$REPO/scripts/ic_environment.sh"
    for tool in cmake nvcc mpicxx srun; do
        command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 1; }
    done
fi
OUT="$REPO/initial-conditions/resized_N${NT}_${SLURM_JOB_ID:?Submit this script with sbatch}"
"$HIT_PYTHON" tools/prepare_crop_reduce.py "$NS" "$NT" "$RES_VALUE" "${INPUTS[@]}" \
    --energy-in "${HIT_ENERGY_IN:-1.0}" --output "$OUT" "$@"
# Read the single computed value back; build and run use exactly the same RES.
RES_VALUE="$("$HIT_PYTHON" -c 'import json,sys; print(format(json.load(open(sys.argv[1]))["RES"],".17g"))' "$OUT/preparation.json")"
printf 'symmetry=%s\nnormalisation=%s\n' "$SYMMETRY" "$NORMALISATION" > "$OUT/symmetry_selection.txt"
printf 'resize_backend=%s\n' "$BACKEND" > "$OUT/resize_backend.txt"
echo "Resize backend: $BACKEND; reduction backend: $REDUCTION; CPU workers: $CPU_WORKERS"
printf 'reduction_backend=%s\n' "$REDUCTION" >> "$OUT/resize_backend.txt"
IC_RANKS="${SLURM_NTASKS:-1}"
[[ "$REDUCTION" == cpu ]] || (( NT % IC_RANKS == 0 )) || { echo 'Target grid must be divisible by compute ranks' >&2; exit 2; }
git rev-parse HEAD > "$OUT/source_commit.txt"
git diff --binary > "$OUT/source_changes.patch"
# Private build only for the stages that need CUDA.
if [[ "$BACKEND" == cuda || "$REDUCTION" == gpu ]]; then
    cmake -S "$REPO" -B "$OUT/build" -DHIT_CONFIG_FILE="$OUT/run.conf" \
        -DHIT_NSS="$NT" -DHIT_RES="$RES_VALUE" -DCMAKE_BUILD_TYPE=Release
    TARGETS=()
    if [[ "$REDUCTION" == gpu ]]; then TARGETS+=(hitMPI); fi
    if [[ "$BACKEND" == cuda ]]; then TARGETS+=(crop_sergio_ic); fi
    cmake --build "$OUT/build" --target "${TARGETS[@]}" -j "${SLURM_CPUS_PER_TASK:-4}"
fi
sha256sum "$REPO/tools/spectral_resize.py" "$REPO/tools/cpu_project_ic.py" \
    "$REPO/tools/prepare_crop_reduce.py" "$REPO/tools/reduced_ic.py" \
    "$REPO/tools/reflect_ic.py" "$REPO/tools/publish_prepared_ic.py" > "$OUT/executable_and_tool_sha256.txt"
if [[ "$REDUCTION" == gpu ]]; then
    sha256sum "$OUT/build/hitMPI" >> "$OUT/executable_and_tool_sha256.txt"
fi
OUTPUTS=("$OUT/ISO${NT}U.cropped.h5" "$OUT/ISO${NT}V.cropped.h5" "$OUT/ISO${NT}W.cropped.h5")
if [[ "$BACKEND" == cuda ]]; then
    sha256sum "$OUT/build/crop_sergio_ic" >> "$OUT/executable_and_tool_sha256.txt"
    # One process/GPU for cropping, independent of the later solver rank count.
    srun --ntasks=1 "$OUT/build/crop_sergio_ic" "$NS" "$NT" "${INPUTS[@]}" "${OUTPUTS[@]}"
    "$HIT_PYTHON" tools/spectral_resize.py "$NS" "$NT" "${INPUTS[@]}" "${OUTPUTS[@]}" \
        --workers "$CPU_WORKERS" --validate-only --report "$OUT/resize_validation.json"
else
    # Bounded host memory: one x slab at a time.
    "$HIT_PYTHON" tools/spectral_resize.py "$NS" "$NT" "${INPUTS[@]}" "${OUTPUTS[@]}" \
        --workers "$CPU_WORKERS" --report "$OUT/resize_validation.json"
fi
export HIT_IO_RANKS=0
IC_RANKS="${SLURM_NTASKS:-1}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cd "$OUT"
if [[ "$REDUCTION" == cpu ]]; then
    NU="$("$HIT_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["nominal_viscosity"])' "$OUT/preparation.json")"
    "$HIT_PYTHON" "$REPO/tools/cpu_project_ic.py" "${OUTPUTS[@]}" \
        --output-dir "$OUT" --nu "$NU" --workers "$CPU_WORKERS" > initialization.log 2>&1
else
    srun --ntasks="$IC_RANKS" "$OUT/build/hitMPI" > initialization.log 2>&1
    "$HIT_PYTHON" "$REPO/tools/reduced_ic.py" validate \
        --full initialized_full.h5 --reduced initial.projected-reduced.h5 --report validation.json
fi
printf 'Validated resize/reduction: %s\n' "$OUT/initial.projected-reduced.h5"
# Confirm the effective solver viscosity against the requested nominal value.
"$HIT_PYTHON" - "$OUT" <<'PY'
import json, sys, h5py
from pathlib import Path
p=Path(sys.argv[1]); m=json.load(open(p/'preparation.json'))
with h5py.File(p/'initial.projected-reduced.h5') as h: nu=float(h['nu'][0])
error=abs(nu/m['nominal_viscosity']-1)
if error>2e-6: raise SystemExit('Solver viscosity disagrees with generated configuration')
with open(p/'viscosity_validation.json','x') as f:
    json.dump(dict(nominal_nu=m['nominal_viscosity'],actual_nu=nu,actual_code_reynolds=1/nu,relative_error=error),f,indent=2)
PY
if [[ "$SYMMETRY" != none ]]; then
    if [[ "$SYMMETRY" == cubic ]]; then
        ARGS=(--symmetry cubic)
    else
        PLANES=(); for ((i=0;i<${#SYMMETRY};i++)); do PLANES+=("${SYMMETRY:i:1}"); done
        ARGS=(--symmetry planes --planes "${PLANES[@]}")
    fi
    "$HIT_PYTHON" "$REPO/tools/reduced_ic.py" symmetry \
        --input initial.projected-reduced.h5 --output initial.symmetric-reduced.h5 \
        --normalisation "$NORMALISATION" "${ARGS[@]}" > symmetry.log 2>&1
    printf 'Validated symmetric reduced output: %s\n' "$OUT/initial.symmetric-reduced.h5"
fi

# Publish only after all requested validation/symmetry stages succeeded.
PUBLISH_ARGS=()
if [[ "${HIT_UPDATE_RUN_CONFIG:-1}" == 0 ]]; then PUBLISH_ARGS+=(--no-update-config); fi
"$HIT_PYTHON" "$REPO/tools/publish_prepared_ic.py" --case "$OUT" --repo "$REPO" \
    --symmetry "$SYMMETRY" --normalisation "$NORMALISATION" "${PUBLISH_ARGS[@]}"
