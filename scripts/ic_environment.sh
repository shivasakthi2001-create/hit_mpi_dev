#!/bin/bash
# Sourced by preprocessing launchers. Override the site setup with an explicit file.
if [[ -n "${HIT_MODULE_SETUP:-}" ]]; then
    source "$HIT_MODULE_SETUP"
else
    module purge
    module use /shared/spmodules_2026_01/linux-rhel9-x86_64/Core
    module --ignore_cache load gcc/11.5.0-z7mc
    module --ignore_cache load cuda/12.9.1-rccb
    module --ignore_cache load openmpi/4.1.8-6xzv
    module --ignore_cache load openmpi/4.1.8-6xzvfyp/hdf5/1.14.6-kega
fi
# Set HIT_PYTHON to an existing environment containing numpy and h5py.
HIT_PYTHON="${HIT_PYTHON:-python3}"
"$HIT_PYTHON" -c 'import numpy, h5py'
