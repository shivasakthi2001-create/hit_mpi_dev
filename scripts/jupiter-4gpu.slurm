#!/bin/bash -l
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=5
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=00:30:00
#SBATCH --job-name=hit
#SBATCH --output=slurm-%j.log

set -eo pipefail

module --force purge
module load Stages/2025 GCC/13.3.0 OpenMPI/5.0.5 CUDA/12 HDF5/1.14.5

: "${HIT_EXECUTABLE:?Set HIT_EXECUTABLE to the absolute path of hitMPI}"
test -f run.conf
test -x "$HIT_EXECUTABLE"
export HIT_IO_RANKS=${HIT_IO_RANKS:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=1

if [[ ! $HIT_IO_RANKS =~ ^(0|[1-9][0-9]*)$ ]] ||
   (( HIT_IO_RANKS != SLURM_NTASKS - 4 || (HIT_IO_RANKS > 1 && HIT_IO_RANKS % 4 != 0) )); then
    echo 'Set --ntasks to four compute ranks plus HIT_IO_RANKS (0, 1, or a multiple of 4).' >&2
    exit 1
fi

# Use GPU PCI order and reserve separate CPU cores in each GPU's NUMA domain.
for gpu in 0 1 2 3; do
    numa=$(nvidia-smi topo -C -i "$gpu" | grep -Eo '[0-9]+$')
    mapfile -t cores < <(lscpu -p=CPU,NODE | awk -F, -v node="$numa" '$2 == node {print $1}')
    count=$((HIT_IO_RANKS / 4 + 1))
    if (( HIT_IO_RANKS == 1 && gpu == 0 )); then count=2; fi
    for ((slot=0; slot<count; slot++)); do
        export "HIT_CORE_${gpu}_${slot}=${cores[slot]:?Not enough local CPU cores}"
    done
done

srun --ntasks="$SLURM_NTASKS" --cpu-bind=none --gpu-bind=none --kill-on-bad-exit=1 bash -c '
    rank=$SLURM_PROCID
    if (( rank < 4 )); then
        gpu=$rank
        slot=0
    else
        export CUDA_VISIBLE_DEVICES="" UCX_TLS=rc_x,self,sm
        unset UCX_RNDV_FRAG_MEM_TYPE
        if (( HIT_IO_RANKS == 1 )); then
            gpu=0
            slot=1
        else
            writers_per_gpu=$((HIT_IO_RANKS / 4))
            gpu=$(((rank - 4) / writers_per_gpu))
            slot=$(((rank - 4) % writers_per_gpu + 1))
        fi
    fi
    core=$(printenv "HIT_CORE_${gpu}_${slot}") || exit 1
    printf "world rank=%s gpu group=%s cpu=%s visible GPUs=%s\n" "$rank" "$gpu" "$core" "${CUDA_VISIBLE_DEVICES:-none}" >&2
    exec taskset -c "$core" "$1"
' _ "$HIT_EXECUTABLE"
