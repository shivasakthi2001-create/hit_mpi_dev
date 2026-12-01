# Resize spectral initial conditions, reduce, optionally symmetrise

Local branch: `shiva/crop-reduced-symmetry`, based on dev `6c54117`.
CUDA/MPI N32 and N512 validation remains pending. No production run.conf,
solver RK, forcing, PDF or restart implementation is changed.

## Fixed-viscosity reference (set once per shell)

```bash
export HIT_REFERENCE_NSS=512
export HIT_REFERENCE_RES=1.35726
export HIT_ENERGY_IN=1.0
export HIT_PYTHON=/work/projects/special00006/sn54tepu/hit_MPI/reflection_env/bin/python3
```

The reference is a known physical configuration, not necessarily the source grid.
Dev uses Re_code=(sqrt(2)/3*NSS/RES)^(4/3)*energy_in^(-1/3) and nu=1/Re_code.
With unchanged energy_in, auto computes RES_target=RES_reference*NT/N_reference.
Do not change energy_in while claiming the same reference viscosity. The tool
records nominal nu and Re_code and checks the actual initialized HDF5 viscosity
within 2e-6 relative error (solver uses float arithmetic). Measured Taylor
Reynolds number can change after truncation, filtering or symmetry.

The reference environment variables can instead be supplied on each command as
`--reference-nss 512 --reference-res 1.35726`. Explicit command arguments win.
The old numeric third argument remains supported as an explicit TARGET RES;
it does not automatically preserve viscosity. Do not confuse it with reference RES.

## Submit from the dev checkout

The GPU launcher sources scripts/ic_environment.sh. Set HIT_MODULE_SETUP to an
absolute shell script if a different matching compiler/CUDA/MPI/HDF5/CMake stack
is needed. Python requires NumPy and h5py. CMake >=3.21 is required.

First validate a 32-grid conversion, then GPU reload/smoke tests:

```bash
export HIT_SYMMETRY=none HIT_NORMALISATION=none
sbatch submit_crop_reduce.sh 1024 32 auto /path/Ux.h5 /path/Uy.h5 /path/Uz.h5
```

After the required small-grid validation, the same launcher accepts either direction:

```bash
# Downsample
sbatch submit_crop_reduce.sh 1024 512 auto /path/Ux.h5 /path/Uy.h5 /path/Uz.h5
# Upsample; resource requests must be chosen for this much larger target
sbatch submit_crop_reduce.sh 1024 1536 auto /path/Ux.h5 /path/Uy.h5 /path/Uz.h5
# Same resolution, conversion only
sbatch submit_crop_reduce.sh 1024 1024 auto /path/Ux.h5 /path/Uy.h5 /path/Uz.h5
```

Inputs are three packed spectral `/u` datasets, C shape [NS,NS,NS+2]. The size
arguments select the operation automatically; both must be even and >=8.
No forward FFT is performed. The source and target represent the same periodic
box. Retained coefficients are multiplied by (NT/NS)^3. Downsampling removes
high modes; upsampling fills new modes with zero, not new turbulence.

With the default HIT_RESIZE_BACKEND=cpu, the launcher uses tools/spectral_resize.py with bounded O(NS^2+NT^2) host working
memory. It does not load the source or target volume on a GPU. The existing
standalone CUDA crop_sergio_ic interface also supports both directions, but
still needs an entire source and target component in GPU memory:

```bash
cmake --build BUILD_DIR --target crop_sergio_ic
./crop_sergio_ic 1024 1536 inU.h5 inV.h5 inW.h5 outU.h5 outV.h5 outW.h5
```

That standalone executable only resizes the triplet; it does not configure RES,
write reduced files or apply reflection. Use the launcher for the complete
validated pipeline. Standalone CUDA changes have not been compiled/run locally.

For identity/upsampling, nonzero SOURCE Nyquist planes are explicitly rejected.
This avoids silently losing unpaired modes or inventing a phase convention.
Target Nyquist planes are zero. Nonzero unpaired-mode splitting is not supported.
Finite coefficients and source shapes are checked before streaming outputs.
Outputs are exclusive; partial files from an interrupted job must not be treated
as success. Successful resize_validation.json is written only after rereading
outputs and checking mapping, divergence, Hermitian consistency and Nyquist modes.

## Reduced conversion and optional symmetry

1. Resize and validate the raw triplet BEFORE solver initialization.
2. Existing dev initialization, time=0/max_steps=0, applies its existing filtering,
   solenoidal projection and direct Hermitian consistency operation.
3. Write initialized_full.h5 and initial.projected-reduced.h5; compare them with
   tools/reduced_ic.py. Check effective viscosity against preparation.json.
4. Optionally apply symmetry to the reduced field and save a separate result.

For symmetry in the same job, set these variables before submission:

```bash
export HIT_SYMMETRY=xyz       # none, x, y, z, xy, xz, yz, xyz, cubic
export HIT_NORMALISATION=common  # none or common
sbatch submit_crop_reduce.sh 1024 512 auto /path/Ux.h5 /path/Uy.h5 /path/Uz.h5
```

`common` restores the initialized pre-symmetry energy, not necessarily the raw
Sergio energy. For resizing alone reset BOTH variables to none. The unchanged
separate CPU launcher remains supported:

```bash
sbatch submit_symmetry_reduced.sh /path/initial.projected-reduced.h5 common cubic
sbatch submit_symmetry_reduced.sh /path/initial.projected-reduced.h5 none x
```

Reduced v/w contain complete R2C HALF-spectra, not full complex cubes. U retains
only u_kx0; other U coefficients are reconstructed as -(ky*V+kz*W)/kx. The solver
still holds all three components in memory. Symmetry reconstructs the complete
vector before projection and validates the saved reduced reconstruction.

## Outputs, resources and production runs

Outputs are inside the dev repo:
`results/initial-conditions/resized_N<TARGET>_<JOBID>/`.
Retained triplet names are ISO<TARGET>{U,V,W}.cropped.h5 for backward compatibility,
including upsampled cases. The preparation manifest records the actual operation.
Reports: preparation.json, resize_validation.json, validation.json,
viscosity_validation.json and, when selected, symmetry.log/HDF5 symmetry metadata.
Each job uses a private CMake build and generated zero-step run.conf with identical
NSS/RES values. Original inputs and production executable/config are not overwritten.

Default allocation is one GPU/rank and 4 CPUs with 16G per CPU. This is NOT a
resource guarantee for 1536/2048. Resize is streamed, but solver initialization,
Python reduced validation/symmetry, and MATLAB analysis still use full volumes.
Request enough CPU/GPU memory; e.g. override ranks and typed GPUs together using
`sbatch --ntasks=2 --gres=gpu:a100:2 submit_crop_reduce.sh ...`. Target grid must
be divisible by compute ranks; existing solver decomposition limits still apply.
No dedicated I/O ranks are assigned. No performance improvement is claimed.

The generated run.conf is for conversion, not a production duration. A production
run must use the same NSS, RES and energy_in, point read.file to the selected new
reduced file, and keep restart.from empty for a fresh initial condition. Set its
forcing, duration and other physics explicitly. Resizing is not an exact restart.
Runtime symmetry monitoring has not been ported into dev by this workflow.

Before production: N32 CUDA/MPI smoke/reload tests, then N512 first-50-step
regression against read-only gound_truth/run-55580608 with matching settings.
Compare intentional IC changes separately from unchanged-input regression.

## MATLAB initial-condition checks

Run tools/matlab/iccheck/run_iccheck.m after setting the input paths. The same
entry point supports smaller, equal and larger targets. It compares all target
coefficients, including zero padding, and keeps reduced initialization separate.
Source upsampling/identity requires zero Nyquist planes, matching the resizer.

Set options.viscosity explicitly or provide initializedReducedFile so /nu can
be read. initial_physical_scales.csv reports nu, epsilon, fluctuation u_rms,
and the conventional isotropic-definition Taylor scale and Re_lambda. These are
measured snapshot diagnostics, not proof of isotropy or enforced equality of Re_lambda.
Without a supplied/loaded viscosity, nu-dependent columns are NaN, not guessed.
No SST history or T_ref is computed. See tools/matlab/iccheck/README.md.


## Select CPU or CUDA resizing

Before submitting the same submit_crop_reduce.sh command:

```bash
export HIT_RESIZE_BACKEND=cuda  # build and run crop_sergio_ic on one GPU
# or
export HIT_RESIZE_BACKEND=cpu   # default: streamed CPU resizing
```

Only the resize stage changes. Both paths use the same coefficient-mapping,
Hermitian, divergence and Nyquist validation before dev initialization. CUDA
outputs are checked with spectral_resize.py --validate-only, without rewriting
them. The selected backend is saved in resize_backend.txt; the CUDA executable
hash is recorded when selected. Invalid backend names abort submission-script
execution. There is no automatic fallback after CUDA failure.

The allocation remains one GPU, four CPUs and 64 GB host memory by default.
Even CPU resizing still needs the GPU for the later solver initialization.
CUDA cropping runs one process and requires source/target component storage on
one GPU. File I/O and numerical validation remain CPU operations. No speedup is
claimed without benchmarking. Automatic RES, optional symmetry and MATLAB
formats are identical for both backends. Cluster CUDA N32 validation and CPU/
CUDA coefficient comparison are required before production, then N512 checks.
