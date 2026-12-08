#!/bin/bash
#SBATCH --job-name=SYMMETRY_REDUCED_IC
#SBATCH --account=special00006
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16G
#SBATCH --time=01:00:00
#SBATCH --output=symmetry_reduced.%j.out
#SBATCH --error=symmetry_reduced.%j.err
set -euo pipefail
REPO="$(cd "${HIT_REPO:-${SLURM_SUBMIT_DIR:-.}}" && pwd)"
if [[ $# -lt 3 ]]; then
    echo "Usage: sbatch submit_symmetry_reduced.sh reduced.h5 none|common x [y z]" >&2
    echo "   or: sbatch submit_symmetry_reduced.sh reduced.h5 none|common cubic" >&2
    exit 2
fi
cd "$REPO"
HIT_PYTHON="${HIT_PYTHON:-python3}"
"$HIT_PYTHON" -c 'import numpy, h5py'
INPUT="$1"; NORMALISATION="$2"; shift 2
case "$NORMALISATION" in none|common) ;; *) echo 'Choose none or common normalization' >&2; exit 2;; esac
if [[ "$1" == cubic ]]; then
    [[ $# -eq 1 ]] || { echo 'cubic takes no planes' >&2; exit 2; }
    SYMMETRY=cubic
    ARGS=(--symmetry cubic)
else
    SYMMETRY="$(printf '%s\n' "$@" | sort | tr -d '\n')"
    ARGS=(--symmetry planes --planes "$@")
fi
OUT="$REPO/initial-conditions/symmetry_${SLURM_JOB_ID:?Submit this script with sbatch}"
mkdir -p "$REPO/initial-conditions"
mkdir "$OUT"
git rev-parse HEAD > "$OUT/source_commit.txt"
git diff --binary > "$OUT/source_changes.patch"
sha256sum tools/reduced_ic.py tools/reflect_ic.py > "$OUT/tool_sha256.txt"
"$HIT_PYTHON" tools/reduced_ic.py symmetry --input "$INPUT" \
    --output "$OUT/initial.symmetric-reduced.h5" \
    --normalisation "$NORMALISATION" "${ARGS[@]}" > "$OUT/symmetry.log" 2>&1
printf 'Validated symmetry output: %s\n' "$OUT/initial.symmetric-reduced.h5"

PUBLISH_ARGS=()
if [[ "${HIT_UPDATE_RUN_CONFIG:-1}" == 0 ]]; then PUBLISH_ARGS+=(--no-update-config); fi
"$HIT_PYTHON" "$REPO/tools/publish_prepared_ic.py" --case "$OUT" --repo "$REPO" \
    --symmetry "$SYMMETRY" --normalisation "$NORMALISATION" "${PUBLISH_ARGS[@]}"
