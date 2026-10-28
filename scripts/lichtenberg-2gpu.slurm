#!/bin/bash
#SBATCH --account=special00006
#SBATCH --partition=acc_short
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:v100:2
# N=512 setup keeps full host-side velocity buffers in both MPI ranks.
#SBATCH --mem-per-cpu=32G
#SBATCH --time=00:30:00
#SBATCH --job-name=hit
#SBATCH --output=slurm-%j.log

set -euo pipefail

module purge
module load gcc/11.5.0-z7mc openmpi/4.1.8-6xzv cuda/12.9.1-rccb hdf5/1.14.6-kega

: "${HIT_EXECUTABLE:?Submit with --export=ALL,HIT_EXECUTABLE=/absolute/path/to/hitMPI}"
test -f run.conf
test -x "$HIT_EXECUTABLE"

mpirun --bind-to none -np "$SLURM_NTASKS" "$HIT_EXECUTABLE"
