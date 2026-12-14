#!/bin/bash
# Sourced after optional site module setup. Works with Slurm and ordinary MPI.
hit_launch_mpi() {
    local launcher="${HIT_MPI_LAUNCHER:-mpiexec}"
    local ranks="${SLURM_NTASKS:-${HIT_MPI_RANKS:-1}}"
    case "$launcher" in
        mpiexec) command -v mpiexec >/dev/null || { echo 'mpiexec unavailable after site setup' >&2; return 2; }
                 mpiexec -n "$ranks" "$@" ;;
        srun) command -v srun >/dev/null || { echo 'srun unavailable after site setup' >&2; return 2; }
              srun --ntasks="$ranks" "$@" ;;
        *) echo 'HIT_MPI_LAUNCHER must be mpiexec or srun' >&2; return 2 ;;
    esac
}
