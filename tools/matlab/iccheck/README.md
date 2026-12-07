# Initial-condition comparison in MATLAB

Supports downsampling, same-grid conversion and upsampling. Source/target sizes
select the matching spectral reference automatically; new high modes must be zero.
Identity/upsampling rejects nonzero source Nyquist planes. Input triplet filenames
retain the `.cropped.h5` suffix for compatibility even when upsampling.


Run `run_iccheck.m` in MATLAB after editing its source and crop folder paths
and filenames. For a 32-grid test change the three crop names to ISO32*.cropped.h5.
Optionally set `initializedReducedFile` and `symmetricReducedFile` to absolute
paths of the downloaded reduced HDF5 files. Leave either empty to omit that case.
No SST.m, simulation statistics file or time-reference file is needed.

This is a separate initial-condition tool; no solver code is called or modified.
It imports the existing `Compare_Sergio_and_Cropped_Initial_Conditions_V2_FIXED`
comparison and its four initial-field helpers from the local iccheck workflow.
It does not implement time histories, temporal averaging or T_ref. Reduced
inputs with nonzero time or n_file are rejected. Legacy triplets have no reliable
clock metadata: the caller must select actual initial conditions.

## Comparisons

The original Sergio triplet and raw cropped triplet are required. They are
spectral packed R2C data, not physical-space velocities. The original Fourier
coefficients are compared with the crop using the N^3 normalization and retained
mode mask. The full original and its target-grid low-pass reference remain
separate cases. Optional dev initialized and symmetric reduced fields are added
as distinct cases, not substituted into the raw crop comparison.

The reduced reader loads v,w,u_kx0 in MATLAB [kz,ky,kx] order and reconstructs
U for nonzero kx by incompressibility. The kx=0 plane is retained exactly.
Hermitian endpoint checks precede physical reconstruction; ifftn already supplies
the inverse normalization. No corrective projection is applied by this reader.
The helper expands full spectra for compatibility with the existing plots;
this uses substantial RAM for 512/1024 grids. Processing the original components
one at a time and caching avoids repeated reads, but does not eliminate peak RAM.

## Outputs

`initial_condition_analysis/` is created under the configured crop folder by
default. It contains the original comparison figures and MAT/CSV summaries,
plus `isotropy_diagnostics/` with component means/variances, kinetic energy,
radial and premultiplied spectra, per-case U/V/W fluctuation PDFs, directional
spectra, isotropy coefficients, Reynolds stresses and coordinate reflection
residuals. These are spatial snapshot statistics, not time-averaged PDFs.
Existing PDF conventions and directional spectrum half-folded normalization
are retained. This tool does not add dissipation-normalized spectra or read unrelated simulation statistics.
Set options.viscosity, or load it from an optional reduced file. The new
initial_physical_scales.csv reports nu, epsilon=2*nu*enstrophy, fluctuation u_rms,
and isotropic-definition Taylor scale/Re_lambda for each target-grid stage.
Without viscosity the dependent columns are NaN. Equal nu does not ensure equal Re_lambda.

`spectral_checks.csv` contains target-grid divergence, global relative
Hermitian L2 mismatch, Nyquist maximum and spectral energy for the low-pass,
cropped, and optional reduced cases. Source retained-mode errors are printed
and saved by the original comparison. Hermitian L2 here is not the same metric
as the Python utility's maximum relative endpoint mismatch.

`case_N_reflection_residuals.csv` has rows U,V,W and columns x,y,z, now using
norm(u_i - R u_i)/(2 norm(u_i)), matching the runtime monitor's normalization.
This differs by a factor two from the older standalone MATLAB helper. These
are coordinate-plane checks, not a complete cubic group test: retain Python's
cubic validation report for diagonal reflections. Case numbering is reported in
`component_energy_summary.csv` and the returned Results.caseLabels.

Cache files are keyed by input paths, sizes/mtimes, analysis parameters and
reader/numerical code. Set forceRecompute=true after metadata-preserving input
edits. Closing figures does not remove the cache. Reusing an output directory
replaces its generated plots/reports, never the input HDF5 files.

## Small synthetic verification

From the dev repository, with NumPy and h5py available:

```text
python tests/make_matlab_ic_fixture.py <temporary-fixture-folder>
```

In MATLAB:

```matlab
addpath('tools/matlab/iccheck');
test_iccheck('<temporary-fixture-folder>');
```

The fixture is independently packed by Python/h5py in C order (16 to 8 grid).
Tests cover downsampling, identity, upsampling, U reconstruction including kx=0, full/cropped equality, generated
plots, Parseval, x-reflection, cache reuse and rejection of non-initial inputs.
This does not replace the pending CUDA/MPI cropper smoke test or actual 512-grid
validation. The original P:/code/iccheck files are unchanged.

For report-driven daily use, call `run_prepared_ic(caseFolder)`; it finds the
triplet from `resize_validation.json` and includes reduced/symmetric files when
present. Pass `{sourceU,sourceV,sourceW}` as a second argument after moving a case
between cluster and Windows. See `docs/INITIAL_CONDITION_WORKFLOW.md` for the
PowerShell resize-and-plot wrapper and separate Slurm CPU plotting launcher.
