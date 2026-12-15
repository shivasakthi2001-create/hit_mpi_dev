## Current output layout and simulation configuration (December 2026)

The local PowerShell launcher and the cluster CPU/GPU launchers publish validated
reduced inputs directly under `initial-conditions/`. For example:

```text
initial-conditions/
  ISO32_no_symmetry_resized_N32_JOBID.projected-reduced.h5
  ISO32_no_symmetry_resized_N32_JOBID.projected-reduced.json
  resized_N32_JOBID/
    ISO32U.cropped.h5
    ISO32V.cropped.h5
    ISO32W.cropped.h5
    initialized_full.h5
    initial.projected-reduced.h5
    preparation.json, validation.json, published_ic.json, ...
    run.conf                         # zero-step preparation configuration
    initial_condition_analysis/      # MATLAB figures/tables/cache, when plotted
```

Symmetric filenames use `symmetry_x_none`, `symmetry_xyz_common`, or
`symmetry_cubic_common`, etc., instead of `no_symmetry`. The unique case suffix
prevents collisions between repeated runs. Existing published files are refused.
Case-local reduced files are kept for MATLAB portability. Publication uses a hard
link when supported (no second copy of the field's data), otherwise an exclusive
copy. Do not edit either HDF5 link in place. Deleting the case directory later
leaves the published input intact, but removes its MATLAB inputs/caches and detailed
audit reports: retain those until comparison is complete. A small JSON sidecar
beside the published input retains the case path, viscosity and configuration data.

**New default:** after successful validation and optional symmetry, the launcher
backs up repository `run.conf` as `run.conf.before_ic_TIMESTAMP` and updates only
`application.NSS`, `RES`, `energy_in`, `read.file`, and `restart.from` (cleared for
fresh initial conditions). Runtime, forcing method, output cadence and other
simulation settings remain as configured. `read.file` uses the full published
path; update it if moving a configuration to another machine. The case-local
zero-step `run.conf` remains separate. Never use that zero-step file as a production
simulation configuration. Reconfigure/rebuild the solver for the selected NSS/RES.
Preparing an input does not submit a simulation.

For cluster `auto`, RES and energy_in come from `preparation.json`, preserving the
requested nominal viscosity. The local launcher derives RES from explicit `-Nu`
and the repository's existing energy_in using the solver viscosity formula. No
Taylor Reynolds-number matching is implied. Files with legacy read.U/V/W config
need explicit conversion to read.file first; the helper fails rather than guessing.
Concurrent publications use an exclusive lock; if an interrupted process leaves
`.ic-publication.lock`, check that no preparation is active before removing it.
Do not prepare several competing cases with automatic config updates enabled:
whichever completes last becomes the selected simulation input.

To prepare cases without selecting them in repository run.conf, use
`export HIT_UPDATE_RUN_CONFIG=0` on the cluster or `-NoUpdateRunConfig` locally.
Local `-OutputDirectory` is now optional: by default the case directory is
`initial-conditions/resized_NTARGET_TIMESTAMP`. An explicit directory remains
supported for older workflows. Local `-Symmetry none|x|y|z|xy|xz|yz|xyz|cubic` and
`-Normalisation none|common` select the existing reduced symmetry operation.
`-SkipReduction` produces only the resized triplet and does not publish/update config.

MATLAB is still run with `run_prepared_ic(caseFolder)` (or by the local launcher
unless `-SkipPlots` is set). All plots stay in the case's
`initial_condition_analysis/` subfolder. Cluster resizing does not launch MATLAB;
use `submit_ic_plots.sh` with that case folder afterward. The separate
`submit_symmetry_reduced.sh` also publishes named outputs and updates configuration;
its output folder contains the symmetry-stage data only. Keep the original resize
case for source/cropped comparison.

These layout/configuration defaults supersede older examples below that describe
leaving repository run.conf untouched. No existing data is moved by installing this
update. Only future launcher runs use the new layout. No solver numerics, reduced
storage format, viscosity physics or MATLAB analysis formulas changed.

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
`initial-conditions/resized_N<TARGET>_<JOBID>/`.
Retained triplet names are ISO<TARGET>{U,V,W}.cropped.h5 for backward compatibility,
including upsampled cases. The preparation manifest records the actual operation.
Reports: preparation.json, resize_validation.json, validation.json,
viscosity_validation.json and, when selected, symmetry.log/HDF5 symmetry metadata.
Each job uses a private CMake build and generated zero-step run.conf with identical
NSS/RES values. Original inputs and production executable/config are not overwritten.

Default allocation is one GPU/rank and 4 CPUs with 16G per CPU. This is NOT a
resource guarantee for 1536/2048. Resize is streamed, but solver initialization,
Python reduced validation/symmetry, and MATLAB analysis still use full volumes.
Request enough CPU/GPU memory; e.g. override ranks and GPU count together using
`sbatch --ntasks=2 --gres=gpu:2 submit_crop_reduce.sh ...`. Target grid must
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


## Complete cluster example: original 1024 to reduced 32, CUDA backend

Run this from the cluster login shell to submit a compute-node job. The original
Sergio triplet remains in `hit_MPI`; the tools and new outputs belong to
`hit_MPI_dev`. The Python environment must contain NumPy and h5py.

```bash
cd /work/projects/special00006/sn54tepu/hit_MPI_dev

export HIT_RESIZE_BACKEND=cuda
export HIT_REFERENCE_NSS=512
export HIT_REFERENCE_RES=1.35726
export HIT_ENERGY_IN=1.0
export HIT_SYMMETRY=none
export HIT_NORMALISATION=none
export HIT_PYTHON=/work/projects/special00006/sn54tepu/hit_MPI/reflection_env/bin/python3

sbatch \
  --nodes=1 \
  --ntasks=2 \
  --cpus-per-task=8 \
  --mem-per-cpu=8G \
  --gres=gpu:2 \
  --constraint=nvd \
  --time=01:00:00 \
  submit_crop_reduce.sh 1024 32 auto \
  /work/projects/special00006/sn54tepu/hit_MPI/Ux.010.1024-004.h5 \
  /work/projects/special00006/sn54tepu/hit_MPI/Uy.010.1024-001.h5 \
  /work/projects/special00006/sn54tepu/hit_MPI/Uz.010.1024-003.h5
```

These command-line resource options override the launcher's defaults: one node,
two tasks, eight CPUs per task (16 CPUs total), 128G requested host memory and
two NVIDIA GPUs. `--gres=gpu:2` does not restrict the GPU model to A100.
The CUDA resizing stage uses one process/GPU; the subsequent zero-step dev
initialization uses two MPI tasks. Allocating two GPUs does not make the cropper
itself a two-GPU program or guarantee a shorter queue wait.

`1024 32` specifies source and target resolution. `auto` computes
`RES_target = 1.35726 * 32 / 512 = 0.08482875`. With the same `energy_in`, this
preserves the nominal viscosity of the specified 512 reference configuration;
it does not guarantee unchanged measured Taylor Reynolds number after cropping.
`none` disables additional coordinate/cubic symmetrisation and energy rescaling.
For another target, replace `32`; both downsampling and zero-padding upsampling
are supported subject to the validation and memory requirements above.
For reflections use, for example, `HIT_SYMMETRY=xyz`; for cubic symmetry use
`HIT_SYMMETRY=cubic`. Set `HIT_NORMALISATION=common` only with a symmetry selection
when a common energy-restoring factor is wanted. Symmetry is applied after the
initial reduced conversion, producing a separate reduced output.

Outputs are saved under
`initial-conditions/resized_N32_JOBID/`, including
`initial.projected-reduced.h5` and validation reports. Optional symmetry produces
`initial.symmetric-reduced.h5`. Full intermediate files are retained for checks;
original input files are not overwritten. Job logs are `crop_reduce.JOBID.out`
and `crop_reduce.JOBID.err` in the submission directory. Replace `JOBID` with the
number returned by `sbatch` when inspecting logs.

This is a submission recipe, not evidence that CUDA/MPI validation has passed.
Check the job logs and validation reports before using the output for DNS.


## Local multicore CPU resizing

`tools/spectral_resize.py --workers 3` enables process-based CPU parallelism on
Windows or Linux. Default `--workers 1` retains serial behavior. Input scans,
component resizing and coefficient comparisons distribute U/V/W over at most
three processes. Spectral metrics split the x slabs over the requested workers.
Each HDF5 output has exactly one writer; workers open their own input handles.
Only paths and scalar diagnostic sums cross process boundaries, not full fields.
Memory remains slab-based per worker. More workers increase concurrent I/O and
memory; they do not guarantee a speedup, especially on network drives.

PowerShell example (run from this repository; choose a NEW output folder):

```powershell
python -m venv .venv-ic
.\.venv-ic\Scripts\python.exe -m pip install -r tools/requirements_reflection.txt
$sourceDir = 'P:\intialc\owngen\cropped_spectral_N512_55620969'
$targetN = 256 # use 768 for upsampling the same 512 source
$outputDir = "P:\intialc\owngen\cpu_resize_N$targetN"
New-Item -ItemType Directory -Path $outputDir -ErrorAction Stop
.\.venv-ic\Scripts\python.exe tools/spectral_resize.py 512 $targetN `
  "$sourceDir\ISO512U.00.000.h5" "$sourceDir\ISO512V.00.000.h5" "$sourceDir\ISO512W.00.000.h5" `
  "$outputDir\ISO${targetN}U.cropped.h5" "$outputDir\ISO${targetN}V.cropped.h5" "$outputDir\ISO${targetN}W.cropped.h5" `
  --workers 3 --report "$outputDir\resize_validation.json"
```

This standalone command needs no GPU, MPI or Slurm. It creates a spectral
triplet, not the solver-initialized reduced file. Run the existing MATLAB
`tools/matlab/iccheck/run_iccheck.m` with these source/output paths to generate
all initial-condition comparisons. The viscosity-dependent plots/tables require
an explicitly known viscosity; grid resizing alone does not determine it.

For cluster CPU resizing or parallel validation of CUDA output, set
`HIT_RESIZE_WORKERS=3` before submitting `submit_crop_reduce.sh`. The launcher
rejects worker counts exceeding allocated CPUs per task. The reduced conversion
stage still uses the GPU solver. Successful reports record `cpu_workers`; resize
reports also record input-validation, read/map/write, output-validation and total
wall times. The read/map/write timing includes I/O and is not pure compute time.
A failed validation produces no success report; partial outputs may remain and
must not be treated as validated initial conditions.

## Daily commands: local resizing and plotting

Use `scripts/resize_ic_local.ps1` from PowerShell. It creates a new full spectral
triplet, validates it, and runs all existing initial-condition MATLAB figures.
It also performs CPU projection and writes a validated reduced file locally.
It does not execute the dev solver. Optional symmetry and GPU initialization
remain available in the cluster reduced-field workflow below. No production solver
configuration is edited. Upsampling zero-pads Fourier modes; it does not invent
unresolved small-scale turbulence. Preserving viscosity does not guarantee
identical measured Taylor Reynolds number after truncation or symmetry.

One-time Python setup (or pass your existing environment with NumPy/h5py):

```powershell
cd P:\Backup\dev_branch_code\hit-cuda-mpi-dev
python -m venv .venv-ic
.\.venv-ic\Scripts\python.exe -m pip install numpy h5py
```

Daily example with the locally validated 512 source:

```powershell
cd P:\Backup\dev_branch_code\hit-cuda-mpi-dev
$source='P:\intialc\owngen\cropped_spectral_N512_55620969'
$target=256  # 256 downscales; 768 upscales this 512 source
$out="P:\intialc\owngen\resized_N${target}_$(Get-Date -Format yyyyMMdd_HHmmss)"
.\scripts\resize_ic_local.ps1 -SourceN 512 -TargetN $target `
  -InputU "$source\ISO512U.00.000.h5" `
  -InputV "$source\ISO512V.00.000.h5" `
  -InputW "$source\ISO512W.00.000.h5" `
  -OutputDirectory $out -Workers 3 -Backend cpu -Nu 0.001 `
  -Python '.\.venv-ic\Scripts\python.exe' `
  -Matlab 'C:\Program Files\MATLAB\R2024a\bin\matlab.exe'
```

`-Workers 1` is serial; `-Workers 3` enables CPU multiprocessing. Component
read/write stages use at most three processes. `-SkipReduction` retains the
previous full-triplet-only behavior. `-SkipPlots` skips MATLAB but still projects and
validates. `-Backend cuda -CudaExecutable 'PATH_TO_COMPILED_CROPPER'` selects a
locally compiled CUDA cropper; a compatible NVIDIA device/toolchain is required.
The local CUDA option has not been exercised on this Windows machine.
The wrapper refuses an existing output folder. Partial files after failure are
not validated outputs. Plotting can be retried without repeating the resize:

```matlab
addpath('P:\Backup\dev_branch_code\hit-cuda-mpi-dev\tools\matlab\iccheck');
run_prepared_ic('P:\intialc\owngen\YOUR_PREPARED_CASE');
```

The helper reads `resize_validation.json`, locates the full triplet in that
case folder, and automatically includes `initial.projected-reduced.h5` and
`initial.symmetric-reduced.h5` if present. It reuses analysis caches and writes
figures/tables to `initial_condition_analysis` within the case. Full source and
resized triplets must be retained for this comparison. For a cluster case copied
to Windows, override its Linux source paths with local originals:

```matlab
run_prepared_ic('P:\intialc\owngen\COPIED_CASE', {
 'P:\intialc\sergio\Ux.010.1024-004.h5',
 'P:\intialc\sergio\Uy.010.1024-001.h5',
 'P:\intialc\sergio\Uz.010.1024-003.h5'});
```

## Daily commands: cluster reduced initialization and optional symmetry

Fetch the published feature branch without overwriting local edits:

```bash
cd /work/projects/special00006/sn54tepu/hit_MPI_dev
git status --short
git fetch origin
git switch shiva/crop-reduced-symmetry
git pull --ff-only origin shiva/crop-reduced-symmetry
```

If status reports local edits, preserve them before switching/pulling; do not
use reset or force-pull. Check `git remote -v`: the example assumes origin is
your `shivasakthi2001-create/hit_mpi_dev` repository.

```bash
cd /work/projects/special00006/sn54tepu/hit_MPI_dev
export HIT_RESIZE_BACKEND=cpu   # cpu or cuda
export HIT_RESIZE_WORKERS=3     # 1 serial; 3 parallel CPU (also CUDA validation)
export HIT_REFERENCE_NSS=512
export HIT_REFERENCE_RES=1.35726
export HIT_ENERGY_IN=1.0
export HIT_SYMMETRY=none       # none, x, y, z, xy, xz, yz, xyz, cubic
export HIT_NORMALISATION=none  # common to restore energy after selected symmetry
export HIT_PYTHON=/work/projects/special00006/sn54tepu/hit_MPI/reflection_env/bin/python3
TARGET=256                    # use 1536 to upscale the 1024 source
SOURCE=/work/projects/special00006/sn54tepu/hit_MPI
sbatch --nodes=1 --ntasks=2 --cpus-per-task=8 --mem-per-cpu=8G \
  --gres=gpu:2 --constraint=nvd --time=01:00:00 \
  submit_crop_reduce.sh 1024 "$TARGET" auto \
  "$SOURCE/Ux.010.1024-004.h5" \
  "$SOURCE/Uy.010.1024-001.h5" \
  "$SOURCE/Uz.010.1024-003.h5"
```

`auto` derives RES from the reference NSS/RES to preserve the nominal viscosity
for unchanged energy input. Use the actual reference values of your case.
CPU resizing does not mean this entire job is CPU-only: the later dev solver
initialization requires GPUs. CUDA resizing itself uses one process/GPU; the two
MPI ranks above apply to reduced initialization. Large upscales may need more
memory, GPU capacity and walltime than this example; 1536 is not a tested capacity
claim. Do not run these large jobs on the login node.

Outputs are under `initial-conditions/resized_N<TARGET>_<JOBID>` in the
repository. After successful completion, plot separately on a CPU compute node:

```bash
# Load the site's MATLAB module first, or export HIT_MATLAB=/absolute/path/to/matlab.
command -v "${HIT_MATLAB:-matlab}"
sbatch submit_ic_plots.sh "$PWD/initial-conditions/resized_N256_JOBID"
```

Replace JOBID with the actual job number. MATLAB and a valid batch license are
required on the cluster. The plotting launcher inherits the submitted environment
and does not purge modules. It requests no GPU. Check `ic_plots.<JOBID>.out/.err`.
The same `run_prepared_ic` helper is used on Windows and Linux; no SST simulation
analysis is run. MATLAB may require substantially more memory than slab-based
resizing, especially when comparing 1024 or larger source fields.

## CPU-only local projected reduced initialization

The local PowerShell wrapper now runs `tools/cpu_project_ic.py` after resizing
and before MATLAB. `-Workers` selects CPU processes for resizing and NumPy
threads over disjoint x slabs for projection. HDF5 output and final metrics are
serial; the entire workflow is not fully parallel. Input arrays are shared by
projection threads, not copied per process. Unlike slab-only resizing, projection
and independent validation load full spectra; allow several full complex volumes
of host RAM. This path requires NumPy/h5py, not CUDA, MPI or the solver executable.

The operations mirror fresh dev initialization in `src/setUp.c`,
`src/dealias.cu` and `src/symmetryDirect.cu`: zero mean, rounded radial-shell
cutoff `floor(|k|+0.5) <= sqrt(2)/3*N`, solenoidal projection
`u_hat -= k*(k dot u_hat)/|k|^2`, and conjugate-pair repair. No coordinate
reflection, amplitude rescaling or time integration is performed. Nyquist planes
must already be zero. CPU/GPU floating-point operations can differ (including
CUDA fused multiply-add); numerical equivalence with a running GPU solver is
still pending, not asserted by the CPU tests.

Run on an already resized triplet without repeating the resize:

```powershell
$case='P:\intialc\owngen\YOUR_RESIZED_CASE'
$n=256
.\.venv-ic\Scripts\python.exe tools/cpu_project_ic.py `
  "$case\ISO${n}U.cropped.h5" "$case\ISO${n}V.cropped.h5" "$case\ISO${n}W.cropped.h5" `
  --output-dir $case --nu 0.001 --workers 3
```

The viscosity is explicit in the Python command; the wrapper's `-Nu` defaults
to 0.001 for the current case. Set it to the actual case viscosity and retain
that same value when changing the grid. It is not inferred from NSS alone.
This command does not edit RES or production run.conf. For auto RES calculation
and solver configuration use the cluster preparation path documented above.

Outputs are `initialized_full.h5`, `initial.projected-reduced.h5`,
`validation.json` and `cpu_projection.json`. The reduced schema stores packed
float32 `v`, `w` (N,N,N+2) and `u_kx0` (N,N+2), plus `nu`, `time=0` and
`n_file=0`. Reconstruction recovers U at nonzero kx by incompressibility. These
are fresh initial conditions for `read.file`, not continuation checkpoints.
Files are created exclusively; source files are never overwritten. Only a final
successful `cpu_projection.json` together with `validation.json` signifies
completion. Failed output files may remain and must not be used as validated ICs.
The full projected file is retained to audit reduced reconstruction.

`run_prepared_ic` automatically includes the reduced stage in its diagnostics.
Existing resize-only figures/caches remain the basis of comparison, while the
new stage shows any energy/support change caused by dev initialization.
The radial cutoff can remove energy even when resizing itself preserved it.
Small-grid independent projection/reconstruction tests and local real-field
checks are not substitutes for the required N32 CUDA/MPI smoke test followed by
N512 first-50-step comparison against ground truth; those remain pending.

## CPU-only Slurm resize and reduced initialization

Use `submit_crop_reduce_cpu.sh` for the whole CPU path. It requests one task,
4 CPU cores and 64 GB host memory, with no GPU or NVIDIA constraint. It sets
both `HIT_RESIZE_BACKEND=cpu` and `HIT_REDUCTION_BACKEND=cpu` and calls the shared
pipeline. No solver build, CUDA/MPI module load or srun is used. NumPy/h5py must
be available through HIT_PYTHON; an optional HIT_MODULE_SETUP is still honored.
The script uses the nominal viscosity calculated from the reference NSS/RES
and energy input, not the local PowerShell default viscosity.

```bash
cd /work/projects/special00006/sn54tepu/hit_MPI_dev
export HIT_PYTHON=/work/projects/special00006/sn54tepu/hit_MPI/reflection_env/bin/python3
export HIT_RESIZE_WORKERS=3
export HIT_REFERENCE_NSS=512
export HIT_REFERENCE_RES=1.35726
export HIT_ENERGY_IN=1.0
export HIT_SYMMETRY=none
export HIT_NORMALISATION=none
SOURCE=/work/projects/special00006/sn54tepu/hit_MPI
sbatch submit_crop_reduce_cpu.sh 1024 32 auto \
  "$SOURCE/Ux.010.1024-004.h5" \
  "$SOURCE/Uy.010.1024-001.h5" \
  "$SOURCE/Uz.010.1024-003.h5"
```

Start with target 32 for the cluster smoke test; then select the desired target
and an appropriate host-memory/walltime allocation. Source 1024 is unchanged.
Results use the same `initial-conditions/resized_N<TARGET>_<JOBID>` layout,
including full and reduced fields, reports and optional symmetric reduced file.
Use `submit_ic_plots.sh` separately after successful completion, as above.

`submit_crop_reduce.sh` retains GPU reduced initialization by default. Its
`HIT_REDUCTION_BACKEND=cpu|gpu` is independent of `HIT_RESIZE_BACKEND=cpu|cuda`:

| Resize | Reduction | Launcher/resource requirement |
| --- | --- | --- |
| cpu | cpu | CPU-only wrapper; no GPU |
| cpu | gpu | Original launcher; GPU dev initialization |
| cuda | gpu | Original launcher; CUDA resize and GPU dev initialization |
| cuda | cpu | Original launcher; CUDA resize plus CPU projection |

For GPU initialization explicitly use `export HIT_REDUCTION_BACKEND=gpu`.
Selecting CPU reduction in the original GPU-requesting script does not remove
its GPU allocation; use the CPU wrapper for a CPU-only allocation. Shared
launcher errors now report the failed command and line; missing tools are named.
CPU/local Bash tests passed, including optional x symmetry with common energy
normalization. Actual Slurm execution and GPU regression remain pending.


## Python initial-condition plots on a headless CPU node

Use the separate `tools/plot_initial_conditions.py` and
`submit_ic_plots_python.sh` when MATLAB/Qt cannot create figures on the cluster.
This path uses Matplotlib Agg: no MATLAB license, X11, Qt, virtual display or GPU
is required. Existing MATLAB files, its cache, input HDF5 fields, solver code and
run.conf are not modified. It is an initial-condition comparison, not the runtime
velocity-PDF CSV plotter or a simulation time-averaging tool.

Install into the existing IC Python environment (or a dedicated virtualenv):

```bash
cd /work/projects/special00006/sn54tepu/hit_MPI_dev
export HIT_PYTHON=/work/projects/special00006/sn54tepu/hit_MPI/reflection_env/bin/python3
"$HIT_PYTHON" -m pip install -r tools/requirements_ic_plots.txt
sbatch submit_ic_plots_python.sh \
  "$PWD/initial-conditions/resized_N32_58281942"
```

The launcher requests one task, eight CPU cores, 128 GiB requested memory and two
hours, no GPU. The Python process analyzes components sequentially; SciPy inverse
FFTs may use the allocated cores. Histogram and slab-diagnostic work is not fully
parallel. Large original fields still cost time and RAM, even for an N32 target:
source PDFs require the entire original velocity component. Do not run that work
on a login node. `--workers` controls FFT threads, not three simultaneous source
transforms. The launcher caps BLAS/OpenMP threads to avoid oversubscription.

Monitor the submitted JOBID and inspect `ic_python_plots.JOBID.out` and `.err`.
The script exports a tiny `graphics_smoke.png` first. Full completion requires
Slurm COMPLETED/0 and `analysis_complete.json` with status `complete`, not merely
a populated cache or an old image. Re-running overwrites only this Python output
set; it does not remove original inputs or MATLAB plots. Do not mix case choices
in the same directory while a plotting job is active. The `.running` lock prevents
concurrent writers. After a hard kill, remove that lock only after confirming the
job has ended. The completion manifest lists the current figure set (old extra
PNGs can remain if optional input stages were removed since a prior invocation).

Outputs are inside the selected case:

```text
initial_condition_analysis_python/
  graphics_smoke.png
  component_energy_summary.csv
  spectral_checks.csv
  initial_physical_scales.csv
  retained_modes.csv
  variance_ratios.csv
  case_N_radial.csv
  case_N_direction_D.csv
  case_N_fluctuation_pdf.csv
  case_N_reflection_residuals.csv
  case_N_reynolds_stress.csv
  *.png
  cache/*.npz
  analysis_complete.json
```

The script discovers source paths from resize_validation.json, and the raw cropped
triplet by its basenames inside the case. It also includes
initial.projected-reduced.h5 and initial.symmetric-reduced.h5 when present. Reduced
files must have zero time/n_file; simulation checkpoints are rejected. Keep the
source triplet and case-local intermediate files for before/after comparison.
A moved case can override source locations with `--sources U.h5 V.h5 W.h5`.

Local example (in a Python environment with the requirements installed):

```powershell
python tools/plot_initial_conditions.py "P:\path\to\resized_case" --workers 4
```

Options: `--bins 100`, `--workers 1`, `--domain-length 6.283185307179586`,
`--nu VALUE` (only when no reduced file supplies viscosity), `--refresh-cache`.
An explicit nu conflicting with saved viscosity is rejected. Domain is cubic;
2*pi is the existing MATLAB default. A different physical domain must be supplied
explicitly. Cache keys include file path/size/mtime, script and resizer code,
domain and bin count. Python uses its own small diagnostic caches; it does not
load MATLAB .mat caches. Thus the first Python run rereads source components.

### Figures and numerical conventions

For each available stage (original, resized reference, raw resize, optionally
projected reduced and symmetric reduced), export three component PDF panels,
three-axis directional spectra, and three-axis isotropy ratios. Shared figures
show component variances, total/fluctuating kinetic energy, radial spectrum and
premultiplied kE(k). Seven original-style comparisons show original/raw spectra,
common shells, target-reference/raw cumulative energy, three raw component PDFs,
and the middle-plane velocity magnitude. There are 23 analysis figures for four
stages, or 26 for five, plus the small smoke-test image. Titles are above plots;
legends are outside data axes. No VTK or MATLAB MAT output is generated.

- Inputs are packed R2C Fourier coefficients. No forward FFT is applied. Reduced
  U is reconstructed as -(ky V+kz W)/kx away from kx=0, using the saved U plane
  at kx=0. Physical data use SciPy irfftn, which already includes 1/N^3.
- R2C weights are 1 at z=0/Nyquist and 2 inside. Spectral quadratic quantities
  divide by N^6; K has another factor 1/2. Shell indices use floor(|mode|+0.5),
  without division by mode count. E is the shell sum divided by dk=2*pi/L.
- Component variance removes only the global mean. Eii is half the folded
  directional variance density, so 2 sum(Eii dk)=variance, including endpoint
  bins. Isotropy uses (Ell-k dEll/dk)/(2Ett), linear-coordinate differences,
  both transverse components, all three directions. Endpoint ratios and tiny
  denominators (<=1e-10 of peak) are excluded, as in MATLAB. No smoothing.
- PDF density is count/(total samples * bin width). The three-component panels
  subtract each component's spatial mean, with conservative histogram rebinning
  to a shared within-case grid. They are NOT standardized by component RMS.
  Fixed-width bins span measured extrema; MATLAB's automatic bin placement can
  differ. Raw comparison PDFs are also conservatively rebinned from component
  histograms, rather than recounted on new edges as in the legacy MATLAB panels.
  Areas are tested, but pointwise equality of the two histogram discretizations
  is not claimed. A zero constant field gets finite bins around its value.
- Reflection residuals use norm(u-Ru)/(2 norm(u)) and normal-component sign flips,
  with periodic origin reflections x/y/z. These are not cubic group residuals.
  Covariances, divergence, Hermitian endpoint mismatch and Nyquist amplitudes are
  reported. Hermitian inconsistencies above 1e-5 reject physical reconstruction.
  Endpoint relative Hermitian diagnostics have a different denominator from the
  MATLAB full-volume Hermitian diagnostic; compare definitions, not raw ratios.
- Enstrophy comes from the spectral curl. epsilon=2 nu*enstrophy; the Taylor
  microscale/Re_lambda use the conventional isotropic definitions. Unknown nu
  leaves those columns undefined; no viscosity is inferred just from N.
  None of these initial snapshots proves statistical isotropy or stationarity.

Validation: `python tests/test_plot_initial_conditions.py` checks N32 Fourier
normalization against an independent full FFT, nonzero Nyquist weights, axis
ordering, PDFs, zero fields, rejection, cache reuse, analytic upsampling/identity,
and all 26 figures. A separate local synthetic 64->32 MATLAB run (makePlots=false)
agreed in component variances/directional spectra to ~4e-16 and total energy to
~1e-8. Physical scales agreed within relative 2e-6. Actual original-1024 cluster
execution remains to be tested; no full DNS regression is implied.

## MPI tiled preparation: reduced output only (local validation; cluster pending)

The existing serial CPU/GPU workflows remain available. The new, separate
`tools/mpi_prepare_ic.py` distributes spectral tiles with mpi4py. MPI is the
interface; the runtime can be Microsoft MPI locally or a compatible cluster
MPI installation (for example OpenMPI). Install `tools/requirements_mpi_ic.txt`
in the chosen Python environment and use a launcher compatible with its MPI.
Serial h5py is sufficient. There is no forward or inverse FFT in preparation.

Files added:

| File | Purpose |
| --- | --- |
| `tools/spectral_tiles.py` | Bounded source hyperslab reads, signed mode mapping, projection, Hermitian repair, symmetry and reduced reconstruction |
| `tools/mpi_prepare_ic.py` | MPI preparation, chunked reduced output, validation, RES/viscosity metadata and radial spectrum CSV |
| `tools/mpi_reduced_pdf.py` | Separate full-grid inverse FFT and PDF analysis directly from the reduced file |
| `submit_prepare_ic_mpi.sh` | Portable CPU MPI preparation Slurm launcher |
| `submit_reduced_pdf_mpi.sh` | Portable CPU MPI PDF Slurm launcher |
| `tools/requirements_mpi_ic.txt` | Python dependencies (MPI runtime installed separately) |
| `tests/test_mpi_prepare_ic.py` | Serial tiled numerical reference tests |
| `tests/check_mpi_ic_integration.py` | Explicit 1/2/4-rank preparation and 2/4-rank FFT/PDF regression |

### Local PowerShell example

Set `$python` to your environment's Python and `$mpi` to its MPI launcher.
Use a fresh output name each time; existing outputs are rejected.

```powershell
cd P:\Backup\dev_branch_code\hit-cuda-mpi-dev
$python = "$env:TEMP\hit-ic-validation\Scripts\python.exe"
$mpi = 'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe'
& $mpi -n 2 $python tools/mpi_prepare_ic.py 1024 32 `
  P:\intialc\sergio\Ux.010.1024-004.h5 `
  P:\intialc\sergio\Uy.010.1024-001.h5 `
  P:\intialc\sergio\Uz.010.1024-003.h5 `
  --output initial-conditions\my_N32.projected-reduced.h5 `
  --reference-nss 512 --reference-res 1.35726 --tile 64
& $mpi -n 2 $python tools/mpi_reduced_pdf.py `
  initial-conditions\my_N32.projected-reduced.h5 `
  --output initial-conditions\my_N32_analysis --max-gib-per-rank 8
```

The two resolution arguments are source and target. A larger target performs
zero-padding, not creation of new turbulent small scales. Add `--symmetry xyz`
or `--symmetry cubic`, optionally `--normalisation common`, to preparation.
Coordinate choices also include x, y, z, xy, xz, yz. The default is none.
Common scaling restores energy after projection to the prepared pre-symmetry
energy, not to the energy removed by cropping/dealiasing. It does not impose
matched Reynolds statistics or matched spectra.

`RES_target = RES_reference * N_target/N_reference` preserves the nominal
viscosity implied by the solver formula at the supplied `energy_in`. RES therefore
changes with target grid size: with reference NSS=512, RES=1.35726, the N32
value is 0.08482875, while nu stays approximately 0.001. This preserves the
nominal Reynolds parameter, not the measured Taylor Reynolds number after
spectral cropping or symmetry projection.

When `submit_prepare_ic_mpi.sh` completes validation, it now selects the saved
reduced file in the repository `run.conf`. It backs up the previous file as
`run.conf.before_ic_TIMESTAMP` and updates only `application.NSS`, `RES`,
`energy_in`, `read.file`, and `restart.from` (cleared for a fresh IC). The
selector checks the sidecar and embedded validation metadata and does not
write three full U/V/W fields. For simultaneous IC experiments, set
`HIT_UPDATE_RUN_CONF=false` and choose the result later with
`python tools/select_mpi_ic.py --repo . --input PATH_TO_REDUCED_H5`.
The direct Python preparation command does not edit `run.conf`. Reconfigure
and rebuild the GPU solver for the selected NSS/RES before running DNS.
GPU reload and solver regression are still required before production use.

### Cluster example (run only after setting your site environment)

```bash
cd /work/projects/special00006/sn54tepu/hit_MPI_dev
export HIT_PYTHON=/path/to/mpi-compatible/environment/bin/python
export HIT_MODULE_SETUP=/absolute/path/to/this_clusters_module_setup.sh
export HIT_REFERENCE_NSS=512 HIT_REFERENCE_RES=1.35726 HIT_ENERGY_IN=1
export HIT_SYMMETRY=none HIT_NORMALISATION=none HIT_TILE=64
export HIT_IC_OUTPUT="$PWD/initial-conditions/my_N32_mpi.projected-reduced.h5"
# Put this site's module commands in HIT_MODULE_SETUP. It is sourced inside
# each job. Account/partition are site-specific.
sbatch --account=special00006 --nodes=2 --ntasks=4 --cpus-per-task=1 \
  submit_prepare_ic_mpi.sh 1024 32 \
  /work/projects/special00006/sn54tepu/hit_MPI/Ux.010.1024-004.h5 \
  /work/projects/special00006/sn54tepu/hit_MPI/Uy.010.1024-001.h5 \
  /work/projects/special00006/sn54tepu/hit_MPI/Uz.010.1024-003.h5
# After preparation finishes and its JSON says validated:
sbatch --account=special00006 --nodes=2 --ntasks=4 --cpus-per-task=2 \
  submit_reduced_pdf_mpi.sh "$HIT_IC_OUTPUT"
```

The MPI IC launchers default to `mpiexec` inside the Slurm allocation.
Set `HIT_MPI_LAUNCHER=srun` only if the site OpenMPI build supports Slurm PMI/PMIx.
Set `HIT_MODULE_SETUP` to a site-owned shell file containing the module commands.
The launch scripts source that file inside each batch job. This is necessary
because interactive module state may not survive entry into an allocation. Shared input/output paths must be accessible on all nodes. No GPUs are
requested by these two scripts. Cluster execution and solver reload are still
pending: these commands are not evidence of a successful multi-node run.

### Output, memory and communication

Preparation saves one HDF5 file with `v`, `w`, `u_kx0`, `nu`, `time`, `n_file`,
a matching `.json` completion/validation report and `.spectrum.csv`. It does
not save full spectral or physical U/V/W intermediates. `v` and `w` retain the
R2C half-space; U is reconstructed away from its stored kx=0 plane. Source
triplets are read only. A `.partial` file is retained on failure. Publication
uses an exclusive same-filesystem hard link; the filesystem must support it.
The JSON report is the final completion marker.

MPI ranks read and compute assigned tiles independently. Coordinate/cubic
partners are read on demand from the original source: this replaces full-volume
partner exchanges with repeated bounded reads. All source coefficients receive
a finite-value scan; retained modes receive divergence/Hermitian checks.
Upscaling or identity resizing rejects nonzero source Nyquist planes.

Rank zero writes bounded incoming tiles to serial, incrementally allocated
chunked HDF5 with a zero fill value. This is **not parallel HDF5/MPI-IO** and
is not an embarrassingly parallel end-to-end implementation: reductions and
worker-to-writer messages remain. Unwritten zero chunks consume no dataset
storage, although allocated chunks can include zeros. No full target array is
gathered. Memory includes O(tile^3) buffers and O(N_target) spectrum arrays.
The single writer and repeated symmetry reads may limit throughput; no speedup
or extreme-grid performance claim has been validated.

The separate PDF program processes one component at a time. It reads kx slabs,
inverts ky locally, uses MPI Alltoall to redistribute into physical-y slabs,
and inverts kx/kz. Thus PDFs require dense distributed memory and FFT transpose
communication. N must be divisible by the number of ranks; the current code
rejects buffers exceeding its 32-bit MPI count range. A conservative memory
estimate is checked against `--max-gib-per-rank`; it is not a hard RSS guarantee.
An extreme sparse IC may be cheap to store but infeasible to transform or run
in the existing dense DNS solver. This implementation makes no 35000^3 claim.

PDF outputs are three PNGs, raw histogram CSVs, standardized CSVs where variance
is nonzero, and `analysis_complete.json`. Histograms use all N^3 physical grid
points, subtract each component's spatial mean, and use counts/(N^3 * bin width).
The standardized CSV uses fluctuation/sigma and sigma*density. This is a single
IC snapshot PDF, not a time average or filtered preview. Matplotlib Agg requires
no desktop/X server. Preparation itself writes a radial CSV. For spectral figures as well as PDFs,
use the combined reduced-file analysis described below.

### Local checks

```powershell
& $python -m unittest discover -s tests -p test_mpi_prepare_ic.py
& $python tests/check_mpi_ic_integration.py --mpiexec $mpi
```

The MPI integration test gathers small test arrays only to compare with an
independent serial inverse FFT. Production PDF code never gathers full fields.
At exact symmetry zeros, tiny FFT round-off can move samples across histogram
bin edges; tests check pointwise fields and bound histogram changes by samples
close to edges instead of demanding identical bin counts.

## All IC diagnostic figures directly from reduced files

Use `tools/mpi_analyze_reduced_ic.py` for the combined spectral/PDF analysis.
It reads reduced files only; it does not recreate or save full U/V/W HDF5 files,
rerun preparation, or change run.conf. Existing MATLAB, CPU/GPU preparation,
PDF-only tools and solver code remain unchanged.

```powershell
cd P:\Backup\dev_branch_code\hit-cuda-mpi-dev
$python = "$env:TEMP\hit-ic-validation\Scripts\python.exe"
& 'C:\Program Files\Microsoft MPI\Bin\mpiexec.exe' -n 2 $python `
  tools/mpi_analyze_reduced_ic.py `
  P:\intialc\owngen\mpi_reduced_local_validation\N32.projected-reduced.h5 `
  --output P:\intialc\owngen\mpi_reduced_local_validation\my_new_analysis
```

Cluster (after installing the updated tools and loading matching MPI/Python):

```bash
export HIT_PYTHON=/path/to/mpi-compatible/environment/bin/python
sbatch --account=special00006 --nodes=2 --ntasks=4 --cpus-per-task=2 \
  submit_reduced_analysis_mpi.sh /absolute/path/initial.projected-reduced.h5
```

The script uses mpiexec by default, or HIT_MPI_LAUNCHER=srun on compatible sites. Set
HIT_ANALYSIS_OUTPUT for a chosen new output directory; its default is beside
that input, named `<input-stem>_analysis_<jobid>`. HIT_TILE defaults to 32;
HIT_FFT_GIB_PER_RANK defaults to 8. `--spectra-only` skips all FFTs and PDFs. For an overlaid cutoff plot, pass several reduced HDF5
files to the same analysis job, optionally followed by `--spectra-only`. The
resulting `spectrum_comparison.png` overlays those reduced cases; it does not
include the original Sergio source unless its spectrum is supplied separately.
The Python command accepts several reduced files before `--output` to generate
one case directory per input and a radial-spectrum comparison. Input filenames
and case order are recorded in the root completion manifest.

Layout:

```text
analysis_directory/
  analysis_complete.json
  spectrum_comparison.png
  case_01/
    spectra/               # 15 PNGs, numerical CSVs, spectral_summary.json
    pdf/                   # 3 PDF PNGs, histogram/standardized CSVs, manifest
  case_02/                 # only when another reduced input was supplied
```

Spectral figure inventory (all titles outside data axes):

| PNG stem | Quantity |
| --- | --- |
| spectrum_k | Radial shell-summed E(k) |
| spectrum_wavelength | E(k) versus 2 pi/k; not a wavelength density |
| premultiplied | k E(k) |
| cumulative_energy | Cumulative fraction of total spectral energy |
| component_variances | Three whole-domain fluctuation variances |
| kinetic_energy | Total and mean-subtracted kinetic energy |
| anisotropy_tensor | b_ij = covariance_ij/(2 K_fluctuation) - delta_ij/3 |
| directional_spectra | Three component spectra along each of x, y, z |
| isotropy | Two transverse isotropy tests for each direction |
| compensated_3D | k^(5/3) E(k)/epsilon^(2/3) versus k eta |
| dissipation_3D | E/(epsilon^(2/3) eta^(5/3)), semilog y versus k eta |
| compensated_longitudinal | 2 k_i^(5/3) E_ii/epsilon^(2/3), all three directions |
| longitudinal_validation | E_ii/(u_eta^2 eta), log-log with semilog inset |
| local_slope | Five-shell log-log regression and -5/3 reference |
| local_slope_R2 | Corresponding fit R squared |

These are **initial snapshot diagnostics**, not time averages, time histories or
proofs of isotropy. Original-vs-cropped full-triplet comparisons and spatial
velocity slices from the old analysis are not available from a single reduced
file. Supply additional prepared reduced files for before/after comparison.
The longitudinal validation plots supply a normalization/format, not an actual
comparison with literature data.

The domain convention is the solver's cubic 2*pi box, so physical dk=1.
Radial shells are rounded |k| bins, without division by mode count. Mean modes
are included in total energy but removed from component variance, covariance
and directional spectra. The directional convention matches the earlier tool:
E_ii is half the folded one-sided variance density, so 2 sum(E_ii dk)=variance.
Literature overlays must use the same convention. Isotropy uses
(E_long-k dE_long/dk)/(2 E_trans), unsmoothed linear-k derivatives, excluding
endpoints and denominators <=1e-10 of their maximum.

Dissipation is computed from this snapshot's spectral curl,
epsilon=nu <|omega|^2>. No statistics.dat or previous Tref is required.
eta=(nu^3/epsilon)^(1/4) and u_eta=(nu epsilon)^(1/4). If epsilon=0, normalized
plots are explicitly skipped in the manifest. Taylor and integral-scale formulas
are labelled as isotropic definitions in the summary, not independent evidence
that the input is isotropic. The anisotropy tensor is undefined for zero
fluctuation energy. Local-slope fits require five positive consecutive shells.

Spectral analysis reconstructs only tiles, reduces 1D spectra and small moment
arrays, and checks radial/directional Parseval, divergence and Hermitian
endpoints. It scans the entire logical grid including zero tiles: this keeps
validation independent of producer metadata, but extreme sparse upscales can
still take substantial I/O/iteration time. PDFs use the separately documented
dense distributed FFT and memory limits. After PDFs, physical and spectral
component variances are compared. A root `status: complete` is written only
after all requested outputs and checks finish.

### Legacy initial-condition figure set with MPI

`submit_compare_initial_ic_mpi.sh` reads the original spectral U/V/W triplet
and a validated prepared reduced file. It reproduces the source-versus-cutoff
figures, common-shell overlay, low-pass/reference PDFs, middle-plane velocity
comparison, component/energy plots, and directional/isotropy diagnostics from
the older `down256` initial-condition workflow. The raw spectral resize is
reconstructed analytically from source coefficients for plotting; no new full
U/V/W files are saved. The projected reduced case is also plotted separately.
The full source PDF needs a physical inverse FFT in temporary rank memory.
Request enough RAM for the source resolution; the job defaults to four ranks
and 32 GiB per rank. This is an initial snapshot comparison, not SST time
statistics or a stationarity assessment. Example:

```bash
export HIT_MODULE_SETUP="$PWD/mpi_ic_modules.sh" HIT_PYTHON="$PWD/.venv-mpi-ic/bin/python"
export HIT_MPI_LAUNCHER=mpiexec
export HIT_ANALYSIS_OUTPUT="$PWD/initial-conditions/test_N32_legacy_comparison"
sbatch --account=special00006 --nodes=2 --ntasks=4 --cpus-per-task=2 \
  --mem-per-cpu=16G --time=04:00:00 submit_compare_initial_ic_mpi.sh \
  1024 32 /path/to/Ux.h5 /path/to/Uy.h5 /path/to/Uz.h5 \
  "$PWD/initial-conditions/test_down_N32.projected-reduced.h5"
```
