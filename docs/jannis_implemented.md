# Jannis implementation and validation record

Implementation changes and their directly related validation are recorded here.
Standalone test campaigns, benchmarks, production operations and post-processing
are preserved in [Jannis's test and run record](jannis_test_runs.md).
Some entries retain their original development chronology; later follow-up notes
record subsequent validation and acceptance without changing earlier evidence.
General timing references: [initial baseline](jannis_test_runs.md#dev-timing-baseline-20261102),
[GPU-timing revalidation](jannis_test_runs.md#gpu-timing-validation-20261116), and
[Nsight profiling](jannis_test_runs.md#nsight-profiling-20261116).

## Combine CFL and statistics MPI maxima (2026-11-02)

- Replace three scalar CFL MPI_Allreduce calls, plus the optional statistics
  collective, with one vector MPI_Allreduce in Fdt: three floats on ordinary
  steps and ten floats on scalar-statistics steps.
- GPU kernels, FFT-padding rules and output definitions are unchanged. Extrema
  were already stored as floats; the previous conversion to double before MPI
  added no precision. Conversion to double now occurs after the maximum.
- The collective remains on COMPUTE_COMM and within the existing RHS/MPI timing
  instrumentation. No feature flag or additional GPU allocation is introduced.
- Independent CPU CFL-reference coverage was added to the integration test.
- N=32 validation passed in job `55854190` on two V100s: timing-on/off/GPU
  builds match each other and the saved baseline for scalar CSVs and full
  probe/checkpoint/final fields. Independent CPU CFL and physical-extrema
  integration passed with 1, 2 and 4 compute ranks, including statistics off.
- N=512 validation passed in job `55854235` on node `gvqc0003`, two V100s,
  one compute rank/GPU. The job completed successfully in 18 minutes.

### Implementation and scope

- Commit subject: **Combine CFL and statistics MPI maxima**.
- Source base: `cc95995` plus `runs/combined-mpi-reduce-20261102/solver-change.patch`.
  The source archive and patch hashes are recorded in that folder's manifest.
- Only the active RK3 Fdt collective sequence changed. The legacy reduceMAX
  helper used by other paths is untouched. Ordinary steps use one three-float
  maximum reduction; sampled steps use one ten-float reduction instead of
  three float scalar reductions and one seven-double reduction.
- Minima retain their existing negative-value encoding. Each GPU result is
  already a float; promoting it to double before maximum selection provided
  no additional precision. Output conversions/definitions remain unchanged.
- No new option, synchronization, full-field copy, GPU kernel, GPU memory
  allocation or file-format change was introduced. The existing MPI timing
  wrapper counts the collective in its existing region. Fdt no longer makes
  the legacy helper's three tiny host allocations/frees.

### Validation sequence and provenance

- Retained evidence: `runs/combined-mpi-reduce-20261102/`; cluster folder:
  `/work/scratch/jw75jula/hit-combined-reduce-20261102`.
- `prepare.py`, `build.sh`, `smoke.sh`, `build512.sh`, `production.sh`, `collect.sh`
  and `analyze.py` retain exact configs, commands and numerical comparisons.
- Build commands follow the preceding baseline: Release, CUDA architecture 70,
  gcc 11.5.0, CUDA 12.9.1, OpenMPI 4.1.8, HDF5 1.14.6; six CPUs/rank,
  3800 MiB/CPU, no dedicated I/O ranks. Source code and compiler flags are
  archived. All timing switches remain controlled through run.conf.
- Smoke builds cover timing on/off and GPU-event timing. The on build also
  builds probe_integration_test. The new independent CPU CFL reference includes
  FFT padding exactly as the unchanged CFL GPU channels do; test extrema
  references exclude padding, matching their separate existing semantics.
- N=32 on/off/GPU results match one another and the previous N=32 baseline;
  independent CFL/extrema integration passes with 1, 2 and 4 ranks.
- Only after N=32 passed, ten 50-step N=512 invocations ran on the same two
  V100 GPUs, interleaving three new timing runs with three runs of the preserved
  baseline executable. Two timing-off runs, a GPU-event run and an exact-input
  ground-truth run were included. Each timing window excludes the first ten
  steps. The saved original production config/input/output cadence is retained.
- For all production variants and old-executable references, scalar/budget CSVs
  are byte-identical and h5diff passes for probes, step-50 full checkpoints and
  full final fields. Spectrum comparisons pass rtol=1e-12, atol=1e-14, accounting
  for the previously documented atomic-summation order variation.
- The original-input reference matches all 50 ground-truth scalar rows (26
  columns), all budget samples and probe quantities exactly. Projected-input
  approximation/cadence differences described in the baseline section remain
  unchanged; they are not new errors from this optimization.
- Ground-truth files were read only. No new baseline replaced stored ground
  truth. Large output fields remain on the cluster; small diagnostics/logs,
  configs, hashes, CMake caches, compile flags and timing CSVs are archived locally.

### Verified collective counts

- N=32: 548 -> 518 total timed collective calls (10 sampled measured steps,
  three calls saved per step).
- N=512: **4420 -> 4332** total timed collective calls in every paired repeat.
  For 40 measured steps with statistics every five steps, this saves
  `32*2 + 8*3 = 88` calls. The counts include other solver collectives; this
  change does not merge spectral-statistics or probe SUM reductions.
- Additional explicit GPU allocation: **0 bytes**.

### Controlled timings

Metric: maximum accumulated RK time across compute ranks / 40 measured steps.
All pairs use the same allocation, GPU placement, configuration and outputs.

| Pair | Old seconds/step | New seconds/step | Observed speedup |
|---|---:|---:|---:|
| 1 | 1.9020543325 | 1.9011394050 | 0.0481% |
| 2 | 1.9040779875 | 1.8438830400 | 3.2646% |
| 3 | 1.9015619600 | 1.8954854575 | 0.3206% |

- New median: **1.8954854575 s/step**; paired median observed speedup **0.3206%**.
  Old median in this allocation: **1.9020543325 s/step**.
- The unusually faster second new repeat creates approximately 3% variation
  across new repeats. Therefore the 0.32% median improvement is not a robustly
  resolved wall-clock gain. The reduction in MPI calls is established; a strong
  end-to-end speedup claim would need more controlled measurements.
- Timing-on whole-process median is 104.13 s versus timing-off median 103.96 s:
  +0.1635%, including startup and final/checkpoint I/O variability. GPU-event
  timing measured 1.901725105 s/step and 104.54 s whole-process time.
- Overlapped regions must not be summed. Compare RK timing, checkpoint I/O,
  final I/O and whole-process elapsed time separately.

### Saved results

- `runs/combined-mpi-reduce-20261102/timings.csv`: full report from new median
  repeat 3, preserving the existing baseline in its separate directory.
- `gpu-timings.csv`, `paired-timings.csv`, `validation-and-timing-summary.json`,
  `manifest.json`, `artifacts.tar.gz`: detailed findings and provenance.
- The functional change and both required validation stages are complete.
  No solver changes beyond this collective combination were included.

Ground-truth spectrum maximum absolute error for this change: `8.6736173798840355e-19`.

- Standalone timing reference: the unchanged-dev baseline and its repeated
  N32/N512 tests are retained in the
  [timing baseline record](jannis_test_runs.md#dev-timing-baseline-20261102).

## Reuse statistics GPU workspace (2026-11-02)

### Change and design

- Commit subject: **Reuse statistics GPU workspace**.
- Source base: `74336c20c1b669b7e160521664eb3da1e3164058` plus the retained
  `runs/reuse-statistics-workspace-20261102/solver-change.patch`.
- Spectral sums, total/component spectra and the physical-statistics fallback
  share one GPU scratch allocation per compute rank. RK2/RK3 reserve the largest
  configured requirement before integration and release it after integration.
- Existing kernels, arithmetic, reductions and explicit synchronization are
  unchanged. Calls finish their copies before returning, so sequential use on
  compute_stream safely reuses storage. Concurrent diagnostic calls would need
  separate ownership; this change does not introduce such concurrency.
- All-disabled configuration requests zero bytes. Probes already allocate their
  own small buffers once and are unchanged. Direct low-level kernel users retain
  lazy allocation/growth, avoiding an incompatible mandatory setup step.
- Explicit teardown resets the pointer/capacity, is idempotent and supports
  recreation. Cleanup is charged to the existing diagnostics timing region;
  initialization is outside RK stepping. Timing-disabled instrumentation still
  compiles away. No new build/config flag or timing-only GPU synchronization.
- Setup sizes the shared allocation to max(scalar/budget bytes, spectrum bytes).
  At N=512 this is 18 KiB for scalar/budget-only, 0.871 MiB for total-spectrum
  only, or **2738592 bytes = 2.612 MiB** for component spectra. Peak requested
  statistics scratch size is unchanged; it now remains resident between
  samples, which changes lifetime/overlap with other allocations. No full-field
  buffer or extra FFT is introduced.

### Required validation sequence

Evidence: `runs/reuse-statistics-workspace-20261102/`; cluster directory
`/work/scratch/jw75jula/hit-reuse-statistics-20261102`.

1. N=32 job **55857408** passed in 17 s. Timing-on/off/GPU-event builds compile
   and produce byte-identical scalar CSVs plus identical probe, full checkpoint
   and final-field datasets. They also match the committed reference.
2. The analytic statistics and CFL/probe integration tests pass on **1, 2 and 4
   ranks**. Alternating scalar/spectrum/component/physical cases exercises reuse
   and growth; added checks cover double cleanup, disabled setup and lazy
   recreation after teardown. Independent CPU CFL/extrema references still pass.
3. N=32 independent-feature job **55857480** passed in 14 s. Scalar-only,
   budget-only, total-spectrum-only and fully disabled cases produce the expected
   files and identical full checkpoints/final fields.
4. N=32 allocation audit **55857540** passed in 8 s. A separate test-only
   LD_PRELOAD wrapper logs cudaMalloc/cudaFree. Each rank allocates exactly one
   178872-byte workspace and frees it exactly once across 20 steps. Disabled
   statistics allocate no workspace. This tracer is NOT used in timing runs.
5. Only after the N=32 numerical/feature smoke stage passed, N=512 job
   **55857529** ran the first **50 steps**, completing in 17:57. Three old/new
   timing pairs, two timing-off runs, a GPU-event run and an exact-input
   ground-truth run all completed. CPU/GPU layout and compiler/flags/configs
   follow the preceding baseline: node gvqc0003, two V100s, one compute rank/GPU,
   six CPUs/rank, 3800 MiB/CPU, no I/O ranks, gcc 11.5.0, CUDA 12.9.1,
   OpenMPI 4.1.8, HDF5 1.14.6, Release, CUDA architecture 70.
6. The allocation-audit job overlapped the first changed performance run on
   other GPUs of the same node for eight seconds. That timing pair is explicitly
   excluded. Supplemental job **55859066**, completed in 3:16, provides pair 4.
   Clean paired performance conclusions therefore use **pairs 2, 3 and 4**.
   Both supplemental fields/checkpoints also match exactly. Pair 4 was in a new
   allocation: its absolute times were materially lower for BOTH executables;
   compare within pairs rather than treating all absolute times as equivalent.
7. Scalar/budget CSVs are byte-identical across old/new production variants;
   h5diff passes for probes, full step-50 checkpoints and full final fields.
   The original-input run matches all 50 ground-truth scalar rows (26 columns),
   budget samples and probe quantities exactly. Spectra pass rtol=1e-12 and
   atol=1e-14, accounting for existing atomic-summation roundoff. Approximate
   reduced-input and cadence differences described in the baseline record are
   unchanged. Stored ground truth was read only.

### Reproduction and retained evidence

- `prepare.py` generates isolated configurations. `build.sh` builds N=32
  hitMPI, probe_integration_test and statistics_test; `smoke.sh` and
  `feature-smoke.sh` run the small variants. `allocation-audit.sh` compiles
  `allocation_trace.cpp` and logs actual allocations in a separate job.
- `build512.sh` requires smoke success markers before building N=512. It uses
  `cmake -S . -B build512-MODE -DHIT_CONFIG_FILE=... -DCMAKE_CUDA_ARCHITECTURES=70`
  and `cmake --build ... -j2 --target hitMPI`. All feature choices come from config.
- `production.sh` interleaves changed and preserved committed-reference binaries;
  `clean-pair.sh` adds the uncontaminated fourth pair. `collect.sh` retains
  configs, process times, scheduler logs, hardware/MPI details, compile flags,
  CMake caches, executable/input hashes and small diagnostic outputs.
- `analyze.py` compares the first-50-step results and creates the JSON report and
  `timings.csv` from the median clean repeat. Source and patch hashes are in
  `manifest.json`. Large fields/checkpoints remain on the cluster; runs are
  ignored by Git and are not part of the source changes.

### Controlled performance results

Metric: maximum accumulated time across compute ranks divided by 40 measured
steps, after ten warm-up steps. Diagnostics are compared using TOTAL region
seconds / 40, not per-call averages: cleanup adds one diagnostics entry, giving
81 calls versus 80 in the reference.

| Clean pair | Old RK s/step | New RK s/step | Old diagnostics ms/step | New diagnostics ms/step |
|---|---:|---:|---:|---:|
| 2 | 1.895966742 | 1.891998012 | 2.011547 | 1.824816 |
| 3 | 1.899153185 | 1.894443097 | 1.969938 | 1.813129 |
| 4 | 1.614491315 | 1.609026775 | 2.027174 | 1.828854 |

- Clean paired median diagnostics time reduction: **9.28%**.
- Clean paired median observed whole-step speedup: **0.249%**.
  This is a small effect; absolute timings vary substantially across allocations.
  Do not extrapolate a large overall speedup from reduced allocation counts.
- Clean new median is 1.891998012 s/step; the
  corresponding full breakdown is saved as `timings.csv` from `production-on-2`.
- MPI collective counts are unchanged in every pair: allocation reuse does not
  merge or remove numerical reductions.
- Timing-on versus off whole-process median difference is
  -0.077%, including startup/final I/O variation.
  This is not evidence that timing instrumentation speeds up the solver. The
  GPU-event run reports 1.898847715 s/step and 104.14 s whole-process time.
- Ground-truth spectrum maximum absolute error: 1.7347234759768071e-18.
- Regions overlap and must not be summed. The change is functionally validated
  and removes repeated statistics GPU allocation/free calls. No solver arithmetic
  changes or additional optimizations were bundled into it.

Saved files: `timings.csv`, `gpu-timings.csv`, `paired-timings.csv`,
`validation-and-timing-summary.json`, `manifest.json`, source/patch archives,
allocation traces and `artifacts.tar.gz` in the evidence directory above.

## Configure the forcing cutoff at runtime (2026-11-02)

### Scope and source

- Commit subject: `Configure the forcing cutoff at runtime`.
- Source base: `dev`, commit `6b64846` (reusable statistics workspace).
- Requested sequence: move the existing cutoff to run.conf and test N=32 first;
  then support other cutoffs and perform the complete AGENTS.md validation.
- Changes and validation are recorded here for Jannis; Paul's record is unchanged.
- After validation, the user requested committing and pushing this change on
  2026-11-04. Generated runs remain ignored and outside the source changes.
  Ground truth is read only.

### Implemented behavior and mathematics

- Required `application.forcing_kf = 2;` is a runtime integer. Editing it does
  not require recompilation. Both RK2 and active RK3 read the same configured
  value; scalar budget collection receives it explicitly. Removed implicit
  cutoff defaults from the statistics APIs so budget callers cannot silently
  use a different band.
- Supported interval is `2 <= forcing_kf <= floor(sqrt(2)*NSS/3)`:
  2..15 at N=32 and 2..241 at N=512. This conservatively keeps the forced band
  within the existing radial de-aliasing range and below the Nyquist plane.
  The upper bound is validated against the executable's matched grid size.
- The forced band is strictly `0 < |k| < forcing_kf`, not an inclusive radius,
  shell count, or direct count of modes. RK2/RK3 explicitly exclude the zero
  mode. The same strict boundary and zero exclusion apply to normalization and
  budget input power.
- With normalized Fourier coefficients `a_c = u_hat_c/N^3`, define
  `Q_f = sum_band weight(k_z) * sum_c |a_c|^2`, where real-FFT multiplicity is
  1 on the zero/Nyquist planes and 2 in the interior. Then
  `C_f = ENERGY_IN/Q_f` and the budget input is `C_f * Q_f`.
  `ENERGY_IN` itself remains the existing compile-time constant.
- The old 3x3x2 CUDA stencil cannot normalize larger bands. The general path
  enumerates the compact candidate cube, tests the spherical band, converts
  signed global x/y modes to FFT indices, and reads only its owning MPI slab.
  CUDA reduces in double precision, then converts the local sum to float for
  the existing MPI_FLOAT/MPI_SUM coefficient calculation.
- Retained the original arithmetic/reduction ordering for k_f=2 when local
  x slabs are at least three entries wide. For narrower slabs the general path
  avoids duplicate/out-of-bounds indices in the old three-entry local stencil.
- Kernel execution and D2H are ordered on compute_stream. The host waits for
  the required coefficient, then reduces over COMPUTE_COMM. Existing optional
  forcing/dealias host and GPU timing regions cover this work; no synchronization
  is added solely for timing.
- Missing, wrong-type, fractional, out-of-range and empty-band cutoff settings
  abort with an explicit ERROR before CUDA setup. A valid band with zero,
  nonfinite or unrepresentable total energy/coefficient also aborts rather than
  dividing by zero or advancing invalid state. The setting is required even
  when forcing is disabled; disabling forcing still bypasses normalization.
- The configured cutoff and strict band are printed in the solver log. A restart
  uses the cutoff in its current run.conf, allowing a deliberate physics change.
- No new persistent or per-step GPU allocation: general normalization reuses AUX
  for at most 256 double partials (2048 bytes); each block uses 2048 bytes shared
  memory. No extra FFT or full-grid buffer is introduced. The specialized
  default path retains its existing small shared buffer.

### Reproducible setup and N=32 validation

- Local evidence: `runs/configurable-forcing-20261102/`.
- Remote evidence: `/work/scratch/jw75jula/hit-configurable-forcing-20261102`.
- Same modules, Release flags, CUDA architecture 70, host-staged collective FFT,
  RES=2 and CFL=0.5 as the preceding baseline. One node gvqc0003, two V100-PCIE
  32 GB GPUs, two compute ranks, six CPUs/rank, 3800 MiB/CPU. Analytic tests use
  1, 2, 4 and 16 ranks, oversubscribing the same two GPUs where necessary.
- Commands: `python3 prepare.py`; `bash build.sh`; `sbatch stage1.sh` for the
  configuration-only snapshot, then `sbatch smoke.sh` for the generalized code.
  Final-source recheck uses `sbatch final-smoke.sh`. Configs, source archives,
  logs, CMake caches, flags, input/executable hashes and hardware are retained.
- Configuration-only stage, job 55862327: COMPLETED, 15 s. N=32, 20 steps,
  k_f=2; timing-on/off/GPU-event variants compile and match. Scalar statistics
  and final velocity match the unchanged preceding executable exactly.
- Generalized stage, job 55862433: COMPLETED, 28 s. All integer cutoffs 2..15
  compared with an independent CPU Fourier sum, including every sign, strict
  boundary, MPI ownership, a nonzero mean, and RK3 mode selection.
- Exact final sources, job 55862594: COMPLETED, 27 s. Entire smoke suite rerun
  after explicit signed-index casts and formatting cleanup. Maximum coefficient
  relative error 4.27717167e-8, budget input error 4.27717168e-8, normalized RK
  output error 1.5159967e-8 across all tested rank counts and cutoffs. Limits were
  2e-6 for coefficient/input and 2e-7 for normalized RK output; spectral band
  power agrees with the CPU reference within 1e-11 relative.
- Full 20-step solver cases pass at k_f=2,3,4,8,15, plus forcing disabled.
  All expected diagnostics/probes/final fields exist; timesteps and selected
  scalar outputs are finite. Largest input-power error 8.92558941e-8 versus
  the 2e-6 tolerance. Disabled forcing input is exactly zero.
- Default k_f=2 final fields, checkpoints, scalar statistics and probes match
  the preceding dev executable exactly; timing-on/off/GPU-event states match.
- Missing cutoff, 0, 1, negative, above-limit, fractional, Boolean and int64
  settings all stop with the expected configuration error. Separate zero-energy
  and NaN-band fixtures stop with the expected forcing error.
- Test-harness retry: job 55862500 stopped because an already-submitted script
  reused an existing analytic output filename; exclusive file creation rejected
  it. This was not a solver/math failure. Fresh names were used for the complete
  successful recheck 55862594; failure and retry logs are retained.

### N=512 validation

- Commands: `bash build512.sh` is gated by the successful final-source N=32
  marker; it builds timing-on/off/GPU-event executables with
  `cmake -S . -B build512-MODE -DHIT_CONFIG_FILE=... -DCMAKE_CUDA_ARCHITECTURES=70`
  and `cmake --build ... -j2 --target hitMPI`. Then `sbatch production.sh`;
  `sbatch --dependency=afterok:55862642 boundary.sh`;
  `python3 verify-boundary.py`; `bash collect.sh`; download the archive;
  `python runs/configurable-forcing-20261102/analyze.py` locally.
- Main job 55862642: COMPLETED, 10 min 40 s, gvqc0003, two V100 GPUs and two
  compute ranks. Six 50-step invocations: changed default, unchanged dev
  reference, timing disabled, GPU-event timing, original-input ground truth,
  and runtime k_f=3. Ten warm-up steps leave 40 measured steps.
- Production settings match current run.conf except max_steps=50 and isolated
  absolute paths: projected-reduced ISO512 input, RES=2, CFL=0.5, forcing on,
  scalar/spectrum/component-spectrum/budget cadence 5, 256 probes every step,
  full final field/checkpoint. Reference executable:
  `/work/scratch/jw75jula/hit-reuse-statistics-20261102/build512-on/hitMPI`.
- Default k_f=2 scalar statistics and energy budgets are byte-identical to
  unchanged dev and all timing variants. HDF5 probes, final full fields and
  step-50 full checkpoints compare exactly using h5diff. Spectrum comparison
  passes the established rtol=1e-12, atol=1e-14 allowance for atomic summation.
- Ground truth: read-only `gound_truth/run-55580608/output`, first 50 steps.
  The separate matching-input case reads the original ISO512 U/V/W files from
  `/work/scratch/jw75jula/hit-n512-res2-v100-500steps-20261019-98876a93/initial-conditions/`
  with scalar cadence 1. All 26 scalar columns, budget columns and probe arrays
  match exactly. Spectrum maximum absolute error is 1.734723475976807e-18,
  within rtol=1e-12, atol=1e-14. Stored final ground-truth fields are at a later
  step and are not substituted for a step-50 reference; unchanged dev's full
  step-50 state is the exact field/checkpoint regression reference.
- The production projected-reduced initial field retains its already-documented
  approximation differences against legacy-input ground truth. Maximum probe
  velocity error is 1.430511474609375e-6; spectrum error 1.0616483914205332e-8.
  Budget dk_dt/residual errors are 4.764546787328072e-6 / 4.788226306118304e-6
  and do NOT pass a uniform rtol=atol=1e-6. They reproduce unchanged dev exactly;
  the matching original-input comparison is exact. No tolerance was loosened
  and ground-truth values were not modified.
- Raw accumulated turnovers differ by 3.436056966152172e-6 because production
  samples every five steps and the ground truth samples every step. A separate
  cadence-matched reference computed in memory differs by 1.8215237478080848e-10.
- Runtime k_f=3 completes 50 steps using the same executable, with a different
  trajectory from k_f=2 as expected. Maximum input-power error is
  9.092955788325696e-8, below the 2e-6 tolerance. A changed physical forcing band
  is not expected to match k_f=2 ground truth.
- Upper-bound job 55862726: COMPLETED, 28 s, same node/layout. Runtime k_f=241
  completes five steps, sampling scalars/spectra/budget every step, and writes
  finite TKE/positive dt and final fields. Maximum input-power error is
  5.201963548806532e-8 versus tolerance 2e-6. No recompile was needed.
- Boundary marker visibility on the login node lagged directory listings:
  direct reads returned ENOENT although the successful batch had created them.
  Repeated the same saved-CSV checks independently on the login node, writing
  `boundary-check-summary.json` and `boundary-check-passed.txt`, then collected
  under a fresh archive name. No numerical output was regenerated.
- All successful solver logs were scanned for CUDA, MPI and HDF5/configuration
  errors; no unexpected errors were found. Intentional invalid-input tests are
  retained separately. Current solver/test sources were checked byte-for-byte
  against the tested source archive (65 files).

### Measured timings and retained evidence

- Maximum accumulated RK time across compute ranks / 40 measured steps:
  changed default 1.900693750 s/step; unchanged reference 1.842332723 s/step;
  GPU-event variant 1.899436275 s/step; runtime k_f=3 1.842145600 s/step.
- This one old/new pair observed the new default 3.17% slower. It is not a robust
  performance estimate: earlier repeated tests on this node also showed sizeable
  allocation/run variability. No speed improvement or unchanged-performance
  guarantee is claimed. This request validates configurable forcing numerically.
- Default forcing/dealias region is 41.7183 ms/step versus reference 32.2932;
  diagnostics 1.94382 versus 1.81206 ms/step. Regions overlap and cannot be added.
- Whole-process elapsed: timing-on 104.40 s, timing-off 103.63 s, GPU-event
  104.31 s, unchanged reference 101.94 s, k_f=3 101.90 s. The single on/off
  difference is +0.743%, including startup/final I/O variation.
- Saved locally: `timings.csv`, `gpu-timings.csv`, `validation-summary.json`,
  `manifest.json`, source snapshots/patch, scripts and `artifacts.tar.gz`.
  The remote archive is named `validation-results.tar.gz`. Configs, small
  diagnostics/probes, scheduler/build logs, compile flags/caches, allocation,
  hardware/MPI details and executable/input hashes are retained. Full fields
  and checkpoints remain on the cluster and are excluded from the small local
  archive. Run folders are ignored by Git and will not be committed.
- Validation is complete. The current production integrator is RK3; RK2 reads
  the same setting and is compiled, but no RK2 runtime selector was introduced.

- Longer timing follow-up: a four-pair, alternating-order default-cutoff
  comparison was also completed; its full setup, numerical preservation checks
  and timing spread are in the
  [extended cutoff benchmark](jannis_test_runs.md#forcing-cutoff-timing-20261103).

## Add a standalone Alvelius spectral-force generator (2026-11-03, side conversation)

### Scope and status

- Request: write `forcingAlvelius.cu` as a separate generator. Proposed future
  commit subject: `Add a standalone Alvelius spectral-force generator`.
- Added `src/forcingAlvelius.cu`, public `forcingAlvelius.h`, portable mathematical
  core `forcingAlveliusCore.h`, and independent CPU/CUDA tests. Existing solver
  files, CMakeLists.txt, run.conf, Git state and unrelated work were preserved.
- This is an isolated isotropic generator. It is NOT linked into hitMPI,
  selected by run.conf, or called by RK2/RK3. It does not apply a force to a
  velocity/RHS. No simulation behavior has changed and no commit/push was made.
- Standalone mathematical/device checks passed. Full solver integration and
  the required N=512 production/ground-truth regression remain PENDING; do not
  describe this as a validated production Alvelius simulation implementation.

### Mathematics and interface

- Reference: K. Alvelius, Random forcing of three-dimensional homogeneous
  turbulence (1999), DOI https://doi.org/10.1063/1.870050, equations 6--15 and
  isotropic polarization choice. The module constructs two orthonormal vectors
  perpendicular to each nonzero wavevector, chooses random polarization and
  relative phase, then selects a common phase so Re(u_hat* dot f_hat)=0.
  An independent random sign avoids a biased choice between the two phases.
- The isotropic polarization uses g_A=sin(2 phi), g_B=cos(2 phi). Rest states
  and exactly degenerate phase constraints use an unconstrained random phase.
- The radial shape is Gaussian with STANDARD DEVIATION sigma:
  exp(-0.5*((|k|-k_peak)/sigma)^2). Per-mode weights include 1/|k|^2 and are
  normalized by their exact discrete RFFT-weighted sum, using stable log weights.
  This samples the radial spectrum on the finite lattice; it is not an exact
  prescribed budget for each integer-binned shell. Sigma differs from the
  paper's Gaussian denominator c by c=2*sigma^2.
- Scientific parameters have no implicit defaults: k_min, k_max, k_peak, sigma,
  power and uint64 seed must all be supplied. Band is k_min <= |k| < k_max,
  always excluding zero; k_max <= floor(sqrt(2)*N/3). Grid/slab, finite values,
  power >=0, positive width, peak in band and nonempty resolved support are checked.
  No runtime config parser or selectable compile feature was added.
- For unnormalised solver Fourier coefficients the mode amplitude is
  N^3*sqrt(2*power*fraction/dt), with sum(weight*fraction)=1 and RFFT weight
  1 at kz=0, 2 in the interior. The forced band excludes Nyquist modes.
  Thus the force-only Euler increment has input power
  <u.f> + dt/2*<|f|^2> = power, up to numerical precision. This identity is NOT
  a derivation or guarantee of the current solver's RK3 discrete power input.
- Philox4x32-10 is implemented independently from the counter algorithm of
  Salmon et al. (SC11), with published Random123 known-answer tests:
  https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors .
  Counter contains canonical global FFT-mode ID and the full 64-bit timestep;
  seed is the key. There is no mutable RNG state, MPI-rank seed, cuRAND dependency,
  or step-counter multiplication/overflow. Grid size is part of the FFT-mode ID;
  cross-resolution identity is not promised.
- For stored kz=0 pairs, velocity and mode are mapped to one canonical partner,
  sampled with the same counter, and conjugated back. INPUT HERMITIAN SYMMETRY
  IS A PRECONDITION. The module cannot verify/repair a distributed input field's
  conjugate partners without additional communication. Integration must ensure
  valid initial and stage fields. Force pairs are exact conjugates for valid input.
- API in namespace hit_alvelius: create -> generate -> device_modes/device_values
  -> copy_status_async -> destroy. It uses raw float2 component pointers, not
  either duplicated solver configuration/vectorField declaration. Slab indexing
  is ((local_kx*N)+ky)*(N/2+1)+kz and input must be unshifted Fourier data.
- create allocates compact local mode descriptors, reusable force values and one
  status word. generate queues one status reset and a mode kernel on the caller's
  stream, with no per-step allocation/free, FFT, MPI reduction or hidden host
  synchronization. Caller must order consumption and check asynchronous status;
  a successful enqueue alone does not validate device data.
- NaN/Inf velocities and overflow/all-subnormal nonzero float forces set explicit
  status bits and write NaNs instead of silently dropping power. Invalid dt is a
  host-side error. Zero requested power produces zero force. Empty local slabs
  are valid. destroy clears the handle, supports null cleanup and reports CUDA
  release errors; creation exceptions release already allocated buffers.

### Standalone validation and provenance

- Local evidence: `runs/alvelius-generator-side-20261103/`; remote isolated
  directory `/work/scratch/jw75jula/hit-alvelius-generator-side-20261103`.
  Existing simulation runs/jobs and all ground-truth files were untouched.
- Modules: gcc/11.5.0-z7mc, cuda/12.9.1-rccb, openmpi/4.1.8-6xzv. CPU:
  g++ -std=c++11 -O2 -Wall -Wextra -Isrc. CUDA:
  nvcc -std=c++11 -O3 -arch=sm_70 -DOMPI_SKIP_MPICXX=1 -Isrc,
  with MPI include/library paths from mpic++ --showme. The independent generator
  itself does not depend on MPI; only the partition tests do.
- Commands in saved build.sh/test.sh: build/run CPU N=32 first; then CUDA N=32
  at 1,2,4 ranks; only after these succeed, CPU N=512 and CUDA N=512 at 2 ranks.
  Tests use explicit Parameters fixtures in saved source, not active run.conf.
- Initial V100 test job 55888110 was cancelled while pending by this side task
  and resubmitted for any NVIDIA GPU, since this is correctness, not timing.
  No unrelated job was inspected or cancelled. Initial device tests 55888231
  passed; final targeted extension 55888405 COMPLETED in 13 s on gaqc0003,
  one NVIDIA A100-PCIE-40GB, four CPUs and 16 GB host memory. Multiple MPI ranks
  share the allocated GPU. The sm_70/PTX build ran on this A100; no V100-specific
  performance or timing claim is made.
- CPU checks: three published Philox known-answer vectors; bands [1,2), [1,3),
  [1,4), [1,8), [1,15); solenoidal and velocity-force constraints; exact conjugate
  partners; dt scaling; seed/high-step-bit changes; exact partition reproducibility;
  empty slabs; invalid/empty/numerically unresolved support; and ensemble
  polarization covariance. Largest N=32 band power error 1.49e-14 and normalized
  orthogonality residual 2.99e-16.
- Device checks: dt=0.003, 0.012, 0.0001; force-only power tolerance 3e-7,
  total <u.f> tolerance 5e-6, normalized per-mode divergence/orthogonality 2e-7.
  Across final tests maximum power error 1.01605977e-8, divergence 2.77424637e-8,
  normalized orthogonality 3.07223978e-8, total correlation 3.87740818e-6.
  These finite residuals reflect float storage; do not claim exact zero work
  after rounding or at arbitrarily smaller dt.
- Added targeted checks for the zero-velocity fallback and multi-block generation
  with band [1,8): maximum power error from rest 1.40207557e-9. Zero power is
  checked for exactly zero coefficients; NaN input and overflowing/underflowing
  forces must report errors; status reset, empty slabs, buffer reuse, cleanup,
  generator recreation and a device Philox known-answer vector also pass.
- Offline raw-byte comparisons verify the complete default-band force coefficients
  are identical across the N=32 1/2/4-rank partitions. Stored conjugate partners
  match exactly at N=32 and N=512. Tests write only small mode snapshots.
- validation-artifacts.tar.gz retains sources, build scripts/logs, device logs,
  hardware/allocation/modules, input fixtures in test source, executable/source
  hashes and snapshots. All five current source/test files were checked against
  the tested archive. These artifacts remain ignored by Git.

### Remaining integration work at the standalone-generator stage

The integration items below describe the 2026-11-03 status. The 2026-11-05 entry
records the subsequent implementation and solver validation; long statistical
validation and the separate random phase-shift change remain deferred.

- Add validated runtime method/parameters and compile the module into the solver;
  choose method-specific initialization, application, diagnostics and cleanup.
- Derive and test coupling to the actual accepted dt and RK stages, including
  phase shifts; remove the old Cf contribution only for this method. The module
  deliberately supplies no naive RK application or rescaling shortcut.
- Replace the old CFL/Cf bound and Cf*forced_power budget for this method;
  measure actual discrete injected energy, preserve viscosity intentionally,
  and define restart metadata/seed/step policy. RNG recreation tests are not
  a solver checkpoint/restart validation.
- Attribute integrated work to the existing forcing CPU/GPU timing regions;
  preserve timing-disabled zero instrumentation overhead and measure performance.
- Run the full prescribed N=32 then N=512 simulation routine after wiring it.
  Retain the original method for exact ground-truth regression; Alvelius's new
  trajectory needs its own power/symmetry/incompressibility checks and longer
  statistical validation. Neither production integration nor stationarity,
  full-flow isotropy, RK3 stochastic order or simulation speed has been validated.


## Alvelius integration and direct Hermitian repair (2026-11-05)

Historical record: this section and the following comment-pass record describe the 2026-11-05/06 working implementation. Later split records document the completed commits, fresh validation and metadata/path fixes.

- Commit: not committed. Suggested behavioral subjects are `Integrate configurable
  Alvelius forcing` and `Repair Hermitian boundary pairs before integration`.
  Random phase shifts remain the existing repeated-seed implementation; the
  separately agreed counter-based phase-shift change is not included here.
- Shared runtime `energy_in` defaults to 1, must be finite/positive, and feeds
  both methods and the retained float viscosity formula. `forcing=false` disables
  injection while retaining viscosity. Existing configs default to negative damping.
- Alvelius uses fixed k_min=1 and configurable k_max, k_peak, sigma (2, 1.5, 0.5),
  numeric/RANDOM forcing_seed (default 1000), one accepted-step Philox sample held
  through all RK current/history RHS terms. No full-volume forcing array or extra
  FFT is allocated. Actual accepted endpoint-clipped dt normalizes the force.
  Negative damping retains CFL/Cf; Alvelius uses advective/viscous limits only.
- Compact coefficients are added after each unshifted nonlinear RHS evaluation.
  The same force enters stored RHS history, so the force-only RK increment is dt*f.
  Reusable force/status/reduction buffers are allocated once. Generation, application,
  sampled production, status transfers/waits and direct-repair GPU/transfers/MPI
  have separate optional timing regions. Timing-disabled GPU instrumentation compiles
  away. Full-field nonfinite detection is fused into the existing projection.
- Sampled Alvelius budget uses <u_n.f_n> + dt/2*<|f_n|^2>, spectral dissipation and
  the existing cadence/trapezoidal cumulative estimates. This is explicitly not
  exact coupled RK-stage energy attribution. It uses one extra scalar Allreduce on
  budget sampling steps. Status acceptance uses a stream-specific completion wait;
  its cost must be reported rather than assumed absent. No stage MPI exchange.
- Checkpoints carry typed forcing metadata, resolved uint64 seed and sampled budget/
  turnover history, including asynchronous writer commands. Unchanged RANDOM restarts
  reuse the resolved seed. Changed forcing/viscosity starts a warned new experiment,
  with protected output paths and checkpoint parentage recorded in a provenance
  sidecar. Numeric seeds above signed int64 can be supplied as decimal strings.
- `symmetry="legacy"` preserves the old startup behavior for the uncontaminated
  ground-truth comparison. `symmetry="direct"` uses packed kz=0 conjugate-pair
  averaging, actual peer MPI exchanges, host-staged/GPU-direct buffers, and a repair
  before fresh-run statistics/forcing. Alvelius requires direct. Periodic direct
  repair is after each 1000 completed absolute steps. Source fields/ground truth
  are not modified. Valid full checkpoints are checked, not repaired on resume.
- Numerical limits currently used: total negligible-underflow normalization loss
  bound 1e-10; resumed kz=0 relative L2 symmetry defect limit 2e-5. These are
  implementation protection limits, not claims about statistical acceptance.
- Validation workspace: local `runs/alvelius-integration-20261105`; remote
  `/work/scratch/jw75jula/hit-alvelius-integration-20261105`. GCC 11.5.0, CUDA
  12.9.1, OpenMPI 4.1.8, parallel HDF5 1.14.6, CMake Release, CUDA architecture 70.
  Three variants: timing on/GPU off, timing off, timing on/GPU on.
- Preliminary N=32 job 55976772 completed in 17 seconds on gvqc0002 with two V100s
  (two MPI ranks, six CPUs/rank). Legacy scalar CSV matched the previous validated
  case byte-for-byte; basic Alvelius production and numeric/RANDOM full-restart tests
  passed. This predates final nonfinite checks and the expanded independent repair/
  configuration tests, so it is not final-source validation.
- Final N=32 suite: job 55978026 COMPLETED in 39 s; final cutoff-metadata
  restart checks: job 55978294 COMPLETED in 17 s. The earlier 55977348/55977444
  jobs failed in the Python checker because compute-node NumPy/FlexiBLAS was
  unavailable; 55977936 exposed a test-only comment-matching regex error. These
  harness failures were corrected before the final passing suite. No solver
  numerical failure was accepted as a pass.
- N=32 coverage: all three timing variants and both methods; independent exact
  whole-field repair reference at 1/2/4 MPI ranks (maximum error and boundary-pair
  defect zero); finite configuration/error paths; changed bands/shapes/power;
  forcing disabled; forcing from rest; numeric and RANDOM full restarts;
  changed-seed and negative-damping cutoff warnings; exact asynchronous checkpoint
  restarts with one and two dedicated I/O ranks. Maximum varied-configuration
  sampled-power error was 3.843e-8. CPU core tests also passed.
- N=512 job 55978615 COMPLETED in 15 min 47 s on gvqc0002, one node, two
  Tesla V100-PCIE-32GB GPUs, two compute MPI ranks, six CPUs/rank, no I/O ranks.
  First-50-step runs covered legacy negative damping, repaired-start negative
  damping, Alvelius, and a separate original-input ground-truth regression.
  Legacy and Alvelius each ran timing-on/GPU-events-off, timing-off, and
  timing-on/GPU-events-on. Here "GPU" denotes timing, not communication.
- Ground truth gound_truth/run-55580608 remained read-only. The original-input
  run matched all 26 scalar columns for all 50 rows, every sampled budget column
  (steps 0,5,...,45), and all first-50 probe fields exactly. Spectra passed
  rtol=1e-12, atol=1e-14. The projected-reduced production-input legacy case also
  matched the previous validated production result: scalar/budget bytes, complete
  final velocity state and probes exactly; spectrum maximum absolute difference
  8.674e-19. Reference:
  /work/scratch/jw75jula/hit-configurable-forcing-20261102/cases/production-on-1/result.
- GPU-direct communication: job 55980063 passed on gvqc0002 with two V100s,
  first N=32 (20 steps) then N=512 (50 steps), using the same timing-on builds
  and inputs as host-staged references. Set communication.pipeline=true,
  transfer="gpu_direct", exchange="sendrecv"; other settings/cadences unchanged.
  Scalar/budget columns were exact, complete final velocity and probes exact;
  largest spectrum difference 4.337e-19 (N32) and 8.674e-19 (N512), within
  rtol=1e-12/atol=1e-14. Command: sbatch --gres=gpu:v100:2 --time=00:03:00
  gdirect.sh; script runs gpu_direct_check.py sequentially, stopping if N32 fails.
  Earlier auxiliary launch attempts selected incompatible AMD devices (55979750)
  or an unavailable A100 module stack (55979845); neither reached the solver.
  Job 55979858 completed its N32 solver/velocity checks but a checker-only
  nfile/n_file typo stopped comparison before N512; fixed before final pass.
  These attempts did not require solver changes.
- Across timing variants, final velocity fields and probes were exact for each
  forcing method; scalar/budget files were byte-identical and spectrum differences
  at most 8.674e-19. Alvelius sampled input deviated from target 1 by at most
  5.552e-7. This checks floating-point normalization, not stationary statistics.
- Continuous N=512 Alvelius 50 steps versus full-checkpoint 25+25 restart:
  u/v/w, time, viscosity, step metadata, forcing metadata and concatenated scalar/
  budget rows all exact. Actual RK force-only tests passed first at N=32 then
  N=512: maximum relative increment errors 5.543e-8 and 5.189e-8; relative
  injected-energy errors 5.662e-8 and 7.661e-8, with tolerance 1e-6.
- Final relative kz=0 conjugacy defects after 50 steps were at most 2.605e-8
  for repaired negative damping and 3.271e-8 for Alvelius, below the 2e-5 restart
  guard. The deliberate startup projection changes the imperfect initial field:
  production-input initial spectral TKE changes from 2.35071327113387252 to
  2.24320422241500950. Therefore direct-start trajectories must not be expected to
  match unrepaired-start ground truth. The shipped run.conf selects direct;
  absent symmetry in older negative-damping configs retains legacy behavior.
- Reproduction commands, recorded verbatim in the ignored validation folder:
  bash build.sh; sbatch smoke.sh; sbatch metadata-smoke.sh; bash build512.sh;
  sbatch production.sh. CMake uses -DHIT_CONFIG_FILE=<case>/run.conf
  -DCMAKE_CUDA_ARCHITECTURES=70 -DHIT_BUILD_STATISTICS_TESTS=ON, Release default;
  builds hitMPI and probe_integration_test. Runs use HIT_IO_RANKS=0,
  OMP_NUM_THREADS=1, mpirun --bind-to none -np 2. Dedicated-I/O tests explicitly
  override rank counts. Saved scripts include module versions and checker paths.
  N512 uses NSS=512, RES=2, CFL=0.5, 50 additional steps, stats/spectrum/budget
  cadence 5 and 256 probes every step, with full final checkpoints. Explicit case
  configs record all compile/runtime flags, input paths and output cadence.
- Timing: warmup 10, 40 measured steps, maximum aggregate across compute ranks
  (rank 1). Negative damping with direct repair: 1.865541 s/step; Alvelius:
  1.868545 s/step, a single-run difference +0.16%. This is below typical run-to-run
  variation and is not evidence of a resolved slowdown. Timing-on/off process
  wall times, including initialization/output, were 102.63/102.54 s for legacy
  (+0.088%) and 98.70/98.51 s for Alvelius (+0.193%). GPU-event timing process
  times were 100.68 s (legacy) and 98.77 s (Alvelius), illustrating measurement
  variability; do not interpret the former as a speedup from instrumentation.
- GPU-event timing (N=512 Alvelius, maximum rank aggregate per call): force
  generation 0.013390 ms, application 0.008976 ms per RK RHS (three per step),
  sampled production 0.008064 ms; all maxima on rank 0. Status D2H averaged
  0.008889 ms per timed transfer (rank 0). The CPU completion-wait region was
  41.592 ms per call on rank 0 (48 calls: one per measured step plus sampled
  diagnostic waits). This includes waiting for preceding queued GPU work; it is
  not an additive isolated forcing cost. Regions overlap and must not be summed.
  Startup/periodic repair is outside the 40-step timing window, so the separate
  repair benchmark supplies its measurements.
- Isolated repair benchmark uses one warmup plus three repetitions, identical
  valid velocity fixtures, state copies outside the measured region, and
  MPI_MAXLOC elapsed time after completion. N=32 median legacy/direct times:
  1.797062/0.042192 ms (42.6x); N=512: 3.80594277 s/3.436653 ms (1107.5x).
  This is correction-only speedup, not timestep speedup. Responsible ranks and
  individual repetitions are retained in benchmark logs. Startup allocation is
  not included in this warmed-buffer comparison.
- Saved evidence: runs/alvelius-integration-20261105/validation-artifacts.tar.gz
  and extracted evidence/ contain case configs, solver/checker/build logs, scalar/
  budget/spectrum/timing CSVs, hardware/modules and result summaries. Full-volume
  outputs remain in the isolated cluster workspace. source-final.tar.gz and its
  SHA256 manifest preserve source provenance; all local solver/build/test sources
  match the validated remote sources after newline normalization.
- Remaining limitations: long stationarity/isotropy assessment and the 1000-step
  repair cadence have not been validated by these short runs; the user will inspect
  statistics separately. Random phase shifts remain unchanged. Sampled energy
  budgets are not an exact coupled-RK energy decomposition. No commit or push
  was performed by this implementation task.


## Explain the forcing implementation in source comments (2026-11-06)

- Request: add explanatory comments throughout code added or changed for forcing.
  No behavioral implementation, commit or push is part of this comment pass.
- Annotated 29 source, header, test, build and configuration files. Comments cover
  Alvelius phase/polarization constraints, discrete RFFT normalization, Philox
  global-mode/full-step counters, compact buffer ownership and float error status;
  accepted/clipped-dt generation and fixed-force RK current/history coupling;
  shared power/viscosity and the legacy negative-damping coefficient;
  sampled linear-plus-quadratic production versus coupled-RK energy attribution;
  reduced u reconstruction and the required kx=0 data; direct kz=0 pair repair,
  MPI row mapping, staging and read-only full-checkpoint inspection;
  numeric/RANDOM restarts, sampled histories, asynchronous metadata snapshots,
  provenance, status completion and optional timing regions.
- Test comments describe their fixtures, independent references, actual invariant
  checks and limits of coverage. In particular, reduced/changed-power restart
  helper capabilities are not described as executed scenarios. Existing audit
  limitations in metadata-schema and output-path protection are identified in
  comments; their behavior was not silently fixed during this request.
- Evidence: `runs/forcing-comments-20261106/` contains exact pre-edit copies,
  guarded annotation scripts, `verify.py`, and `comment-only-verification.json`.
  The pre-comment sources match all 69 entries of the 2026-11-05 validated source
  manifest after newline normalization. Archived simulation/validation evidence
  was not edited.
- Verification: `python runs/forcing-comments-20261106/verify.py` confirms identical
  C/C++/CUDA executable tokens and preprocessing directive structure, identical
  Python ASTs with successful syntax compilation, and identical non-comment
  CMake/run.conf tokens. `git diff --check` also passes.
- These are comments/documentation only, so no new N=32/N=512 solver runs were
  launched. Existing numerical results remain the evidence for the unchanged
  executable logic; this entry does not claim newly executed simulation tests.

## Add direct Hermitian pair projection (2026-11-06)

- Commit subject: `Add direct Hermitian pair projection` (forcing split, change 6).
- Isolated from the unfinished Alvelius work on baseline `611c27d`: the solver
  still uses its existing negative-damping forcing and fixed power/viscosity.
  `application.symmetry="direct"` selects pair projection; `"legacy"` retains
  the original FFT round trip. A missing setting selects legacy; the repository
  example explicitly selects direct. Invalid strings/types abort with an error.
- Only the repair method changes here. Both choices retain the existing
  `counter % 1000 == 0` post-RK location: completed steps 1, 1001, etc.
  Moving startup/periodic placement is the following, separately tested change.
- Direct repair snapshots the original three-component kz=0 plane, exchanges
  partner rows using the compute communicator, and writes
  `(a + conjugate(partner))/2`. Self-conjugate imaginary values and the zero mode
  are zeroed. Interior kz modes remain untouched; the dealiased Nyquist plane
  stays zero. Partner maps handle slab boundaries and self-messages.
- GPU maps and two packed planes are allocated once and released at teardown.
  At N=512 on two compute ranks, each GPU needs 6 MiB plus 2 KiB of row maps;
  host-staged MPI additionally uses 6 MiB pinned host memory per rank. There is
  no additional full-volume field. CUDA-aware MPI uses the device planes.
- Repair orchestration, D2H, MPI, H2D and GPU kernels have separate optional
  timing regions. Transfers/kernels use asynchronous CUDA events; readiness waits
  serve communication correctness. Timing results retain communicator-wide
  maximum durations and responsible ranks; overlapped regions are not additive.
- Validation followed AGENTS.md: N=32 first (job `56006386`, 17 s), then N=512
  first 50 steps (job `56006598`). All timing-on, timing-off and GPU-event builds
  compiled and completed both legacy and direct configurations. N=32 ran 20
  steps; production used N=512, RES=2, CFL=0.5, forcing_kf=2, 50 steps, time=0.1,
  scalar/spectrum/budget cadence 5 and 256 probes every step, with warmup 10.
  The ground-truth configuration additionally used scalar cadence 1 and the
  original full ISO512 component inputs.
- Builds: CMake Release, CUDA architecture 70, default Release optimization,
  `HIT_BUILD_STATISTICS_TESTS=ON`; gcc/11.5.0-z7mc, cuda/12.9.1-rccb,
  openmpi/4.1.8-6xzv and HDF5/1.14.6-kega. One node `gvqc0002`, two V100 GPUs,
  two compute MPI ranks, six CPUs/rank, `mpirun --bind-to none -np 2`,
  `HIT_IO_RANKS=0`, `OMP_NUM_THREADS=1`; NVTX disabled. Build/run switches came
  from the corresponding run.conf, with no forcing integration compile options.
- Independent original-pair fixture: exact full-field reference equality,
  unchanged interior modes and idempotence at N=32 with 1/2/4 MPI ranks and
  N=512 with two ranks; two-rank CUDA-aware MPI also passed at both resolutions.
  Legacy scalar/budget CSVs, probe datasets and full final states exactly match
  the prior validated baseline; timing variants match each other exactly for
  those outputs. Spectrum comparisons use rtol=1e-12, atol=1e-14; maximum observed
  variant/baseline spectrum difference was 1.734723475976807e-18.
- Read-only ground truth: `gound_truth/run-55580608/output`, compared through
  byte-identical SHA256-verified cluster copies. All first-50 scalar and budget
  column strings and probe samples match exactly; spectra pass the same tolerance.
  The initial undefined budget derivative is NaN in both files. A checker first
  compared NaN numerically, rejected matching entries, then was corrected to
  exact serialized-column comparison; the completed outputs were rechecked
  without rerunning or altering the simulation or ground truth.
- Direct versus legacy is intentionally not required to be bitwise identical:
  changing FFT roundoff changes the trajectory slightly. Maximum sampled TKE
  differences were 2.1099758837905824e-6 (N=32) and 6.21185025195814e-7 (N=512).
  The direct operation itself matches the independent reference exactly.
- Timing controls, N=512 mean wall step after the first 10 steps: direct on/off/
  GPU-event = 1.8702275 / 1.8823775 / 1.871885 s; apparent overhead versus off
  -0.645% / -0.557%. Legacy = 1.8736275 / 1.8696875 / 1.8652300 s (+0.211% /
  -0.238%). These are single sequential samples, not evidence of a speedup.
  GPU-event direct rk_step maximum = 1871.913 ms/call, rank 1. A separate N=32
  cold first-repair check measured total 1.756 ms (rank 1), MPI 0.1395 ms (rank 1),
  D2H 0.00970 ms and H2D 0.01235 ms (rank 0), and two GPU kernel intervals with
  maximum mean-call 0.02763 ms (rank 0); allocation/startup costs are included.
- Reproduction/evidence: `runs/symmetry-split-20261106/` locally and
  `/work/scratch/jw75jula/hit-symmetry-split-20261106` on Lichtenberg contain the
  isolated `six` source snapshot, final source archive, matching local/cluster
  SHA256 manifests, configs, logs, timing CSVs and summaries. Commands:
  `bash env.sh six build32`; `sbatch job.sh six smoke`; after that passed,
  `bash env.sh six build512`; `sbatch job.sh six production`;
  `bash env.sh six production --recheck` for the corrected read-only checker.
  `python3 validate.py six extras` in the following GPU allocation checked
  invalid selectors and cold GPU-event timing. The reference fixture is runnable
  as `mpirun --bind-to none -np 2 BUILD/probe_integration_test unused.h5 symmetry-reference`;
  add `HIT_TEST_SYMMETRY_GPU_DIRECT=1` for CUDA-aware MPI.
- Limitations: this commit does not move the first correction ahead of fresh-run
  diagnostics, alter forcing, persist diagnostic restart histories, or establish
  a statistically robust timestep speedup. No run directories are committed.

## Repair fresh fields before integration (2026-11-06)

- Commit subject: `Repair fresh fields before integration` (forcing split,
  change 7), following `c1893fc` / `Add direct Hermitian pair projection`.
- In direct mode, fresh fields are repaired after loading, reduced-u recovery
  when applicable, dealiasing and divergence-free projection. This precedes
  the first sampled statistics, forcing coefficient and RK stage. Remove the
  redundant completed-step-1 repair; periodic repair now follows completed
  absolute steps 1000, 2000, etc., including resumed runs. Legacy retains its
  existing startup and post-step-1/1001 schedule for regression compatibility.
- Full-checkpoint continuation is read-only: exchange the saved kz=0 plane and
  check its global relative Hermitian L2 defect (limit 2e-5), aborting on invalid
  or nonfinite symmetry instead of silently repairing the saved field. Wait for
  the received H2D plane on compute_stream before inspecting it on the CPU.
  This readiness wait is required for correctness, not solely for timing.
- No additional FFT or full-volume GPU allocation is introduced; repair and
  inspection reuse change 6's plane workspace. Checkpoint inspection temporarily
  holds CPU copies of the packed original/partner planes and row maps.
- Validation order: N=32 smoke passed first (job `56006584`, 31 s), followed by
  N=512 first-50-step production/restart cases (job `56006768`). All three timing
  builds (on/off/GPU events) and both symmetry selectors compiled and completed.
  N=32 used 20 steps plus independent startup/restart fixtures. N=512 used the
  same N=512, RES=2, CFL=0.5, forcing_kf=2, max_steps=50, time=0.1, diagnostics
  cadence 5, 256 probes every step, and warmup 10 as change 6.
- Identical build/layout controls to change 6: CMake Release, CUDA architecture
  70, `HIT_BUILD_STATISTICS_TESTS=ON`, NVTX off; the recorded gcc 11.5/CUDA 12.9.1/
  OpenMPI 4.1.8/HDF5 1.14.6 modules; one `gvqc0002` node, two V100 GPUs, two
  compute ranks, six CPUs/rank, `mpirun --bind-to none -np 2`, `HIT_IO_RANKS=0`
  and `OMP_NUM_THREADS=1`. Full-component smoke inputs and the production reduced
  input both passed their fresh-start paths. Full checkpoints were used for
  exact restart tests; reduced warm-restart accuracy was not expanded here.
- Startup repair matches an independent NumPy original-pair projection exactly
  at N=32 with 1/2/4 ranks, with zero kz=0 symmetry defect and empty Nyquist plane.
  The full-field fixture also passes at N=512, including CUDA-aware MPI, unchanged
  interior modes and idempotence. Missing/invalid selector handling was checked.
- N=32 full continuation 6 versus 3+3 steps and N=512 50 versus 25+25 reproduce
  all saved velocity coefficients, clock, viscosity and counter exactly.
  Instantaneous flow/budget columns and every concatenated probe dataset are
  exact. Restart spectrum maximum differences are 5.048709793414476e-29 (N=32)
  and 8.673617379884035e-19 (N=512), within rtol=1e-12 and atol=1e-14.
  The N=512 resumed checkpoint defect was 1.2252043098635822e-8, below 2e-5.
- Boundary fixtures copy their own small checkpoints and set counters to 998,
  999 and 1000: repair fires exactly on completed step 1000, with no first-step
  or step-1001 repetition. An intentionally corrupted copied checkpoint aborts
  with the Hermitian error. Tests cover host timing and GPU-event builds.
- Legacy first-50 scalar/budget columns and every probe sample exactly match
  SHA256-verified read-only copies of `gound_truth/run-55580608/output`; spectra
  pass rtol=1e-12, atol=1e-14. Direct-mode scalar/budget CSVs, full velocity state
  and probe datasets exactly match the previously validated combined direct
  implementation under `hit-alvelius-integration-20261105/cases/direct512-on`;
  its spectrum maximum difference is 8.673617379884035e-19. Timing variants also
  agree exactly for scalar/budget/state/probes and within that spectrum bound.
- Startup intentionally changes the first spectral statistics for the known
  non-Hermitian production input: initial TKE is 2.24320422241500950 after repair
  versus 2.35071327113387252 before repair. This is not a bitwise-preserving
  change of the direct startup trajectory; the legacy compatibility regression
  remains exact.
- Existing baseline checkpoint limitation, measured rather than hidden: sampled
  integration histories are not stored in `611c27d`/`c1893fc` checkpoints. Thus
  accumulated turnovers and cumulative budget totals reset on resume, and the
  first resumed budget derivative/residual is undefined. Maximum turnover
  offsets were 0.020118883315709664 (N=32) and 0.0033673239689598596 (N=512).
  N=512 cumulative input/dissipation/residual offsets were 0.0032746779327091718,
  0.00578126293456767 and 7.457429678316141e-6. Instantaneous values remain exact;
  full per-column differences and validity counts are in restart-output summaries.
  History persistence belongs to the unfinished forcing/checkpoint work and is
  deliberately not included in these symmetry commits.
- N=512 mean wall step after warmup, direct on/off/GPU-event:
  1.874435 / 1.824470 / 1.8818475 s (apparent timing overhead +2.739% / +3.145%).
  Legacy: 1.8730775 / 1.8798425 / 1.8759875 s (-0.360% / -0.205%). These single
  sequential samples do not establish a robust performance change. A warm N=32
  boundary repair measured maximum total 0.08789 ms (rank 0), MPI 0.021783 ms
  (rank 1), D2H 0.007136 ms, H2D 0.010816 ms and GPU-kernel mean-call 0.012032 ms
  (rank 0); overlapping regions are not additive.
  The preceding wall-step overhead estimates use rounded rank-zero console
  samples. Communicator-wide rk_step maxima from the timing CSVs are:
  legacy/on: 1873.101800 ms/call (rank 1);
  legacy/gpu: 1876.029390 ms/call (rank 1);
  direct/on: 1874.458670 ms/call (rank 1);
  direct/gpu: 1881.868490 ms/call (rank 1). These maximum-rank measurements accompany the console
  controls; the latter alone do not establish a performance change.
- Reproduction: isolated `seven` snapshot, matching local/cluster source SHA256
  manifests, final source archive and `validation-evidence.tar.gz` under
  `runs/symmetry-split-20261106/` and the matching Lichtenberg scratch directory.
  Commands: `bash env.sh seven build32`; `sbatch job.sh seven smoke`; after
  passing, `bash env.sh seven build512`; `sbatch job.sh seven production`;
  `bash env.sh seven production --recheck`. The Slurm checker initially failed
  on matching initial NaNs, as described for change 6; the corrected read-only
  recheck passed against the completed outputs without changing simulation data.
  The validation driver also ran `python3 validate.py seven extras` for selector
  errors and GPU-event boundary timing. Durable tests are
  `tests/symmetry_reference_test.py`, `tests/symmetry_startup_test.py`, and
  `tests/symmetry_restart_outputs.py`; their top comments document invocation.
- No forcing generator/integrator changes or run directories belong to this
  commit. No long trajectory beyond the first-50 regression window was used to
  reject the change; the 1000-step schedule was tested with copied checkpoints.

## Add a standalone Alvelius spectral-force generator (validated split, 2026-11-06)

- Commit subject: `Add a standalone Alvelius spectral-force generator` (change 1
  of the agreed forcing split), based on `dde5d20`. The earlier side-conversation
  entry records historical standalone work; this entry records the fresh required
  solver regression performed for this commit.
- Add the portable mathematical core, compact CUDA generator and independent
  CPU/device/partition tests. This version generates force coefficients only;
  it is not linked into hitMPI, selected in run.conf, or applied to an RK RHS.
  Normal simulation behavior remains negative damping with the committed
  symmetry choices. No phase-shift changes are included.
- Build the standalone targets through the existing `HIT_BUILD_STATISTICS_TESTS`
  switch; no new source-only compile option. The CUDA-only MPI test explicitly
  uses the C++ linker language so the MPI compiler wrapper supplies its libraries.
- Independent checks cover Philox known answers, transverse polarization,
  Hermitian partners, velocity-force constraints, power/dt scaling, partition
  independence, rest states, zero power, empty slabs, invalid/nonfinite and
  unrepresentable samples, status reset, buffer reuse and cleanup. N=32 uses
  1/2/4 MPI ranks and exact raw-byte partition comparison; N=512 uses two ranks.
  Maximum reported device errors: power 1.01605977e-08,
  correlation 3.87740818e-06, normalized divergence
  2.77424637e-08, normalized orthogonality 3.07223978e-08;
  test tolerances remain 3e-7 / 5e-6 / 2e-7 / 2e-7 respectively.
- AGENTS.md order: N=32 smoke job `56013910` COMPLETED in 12 s before the N=512
  build/run; N=512 job `56014398` COMPLETED in 3:32. Both used one `gvqc0002`
  node, two V100 GPUs, two compute ranks (1/2/4-rank standalone correctness
  fixtures share those GPUs), six CPUs/rank, `HIT_IO_RANKS=0`, OMP threads 1,
  `mpirun --bind-to none`; oversubscription is explicit for partition fixtures.
- CMake Release, CUDA architecture 70, `HIT_BUILD_STATISTICS_TESTS=ON`, NVTX off;
  modules loaded: gcc/11.5.0-z7mc, cuda/12.9.1-rccb, openmpi/4.1.8-6xzv and
  openmpi/4.1.8-6xzvfyp/hdf5/1.14.6-kega. Resolved compiler/library paths and flags
  are retained in the build logs and CMake caches. N=32 timing-on/off/GPU-event
  builds each ran 20 steps; the legacy compatibility case also ran 20 steps.
  N=512 uses the current production N=512, RES=2, CFL=0.5, forcing_kf=2,
  50 additional steps, time=0.1, statistics/spectra/budget cadence 5, 256 probes
  every step and warmup 10. The original-input ground-truth case uses scalar
  cadence 1; NVTX remains disabled.
- N=32 and N=512 direct-mode scalar/budget CSVs, complete final velocity state,
  clock/nu/counter and all probe datasets exactly reproduce the previously
  validated `dde5d20` snapshot. Spectra pass rtol=1e-12, atol=1e-14; maximum
  observed N=512 difference is 1.734723475976807e-18. Legacy N=32 also reproduces
  the prior validated legacy case exactly apart from permitted spectrum sums.
- Against read-only, previously SHA256-verified cluster copies of
  `gound_truth/run-55580608/output`, first-50 scalar and budget column strings
  (including matching initial NaNs) and every probe sample are exact; spectra
  pass rtol=1e-12, atol=1e-14. HDF5 comparisons require dataset equality rather
  than whole-container byte identity. No new timestep timing instrumentation or
  performance claim is introduced by an unlinked standalone generator.
- Evidence: `runs/forcing-split-20261106/one` and
  `/work/scratch/jw75jula/hit-forcing-split-20261106/one`; matching source SHA256
  manifests, binary hashes, compile logs, configurations, process timings and
  summaries are preserved in the local evidence archive. Commands:
  `bash env.sh one build32`; `sbatch --wait job.sh one smoke`; only after passing,
  `bash env.sh one build512`; `sbatch --wait job.sh one production`.
  Standalone commands: `forcing_alvelius_core_test N`,
  `mpirun --bind-to none -np R forcing_alvelius_cuda_test N PREFIX`, then
  `python3 tests/forcing_alvelius_partition_test.py` in the result directory.
- Limitations: this is generator/unchanged-solver validation, not integrated
  Alvelius dynamics, long-run stationarity or a V100 speedup benchmark. Run
  folders and unrelated working changes are excluded from the commit.

## Configure shared injection power and viscosity (change 2; recorded 2026-11-09)

- Commit subject: `Configure shared injection power and viscosity`. Isolated snapshot `two`;
  source SHA256 matches the completed cluster build/test snapshot.
- Read optional application.energy_in once, using 1.0 when absent; require a
  finite, positive, float-representable numeric value even when injection is off.
  Replace per-translation-unit constants with shared host ENERGY_IN/REYNOLDS;
  retain the existing float formula
  Re=(sqrt(2)/3*NSS/RES)^(4/3)*energy_in^(-1/3), nu=1/Re. CUDA wrappers pass the
  resulting values to their kernels. The runtime helper is the single parser.
- N=32 checks power 2 and 0.5, disabled injection with power 2, and rejection of
  zero, negative, overflow, underflow, boolean and string controls. N=512 also
  runs a short power-2 case: maximum input-power error 1.4153151606244307e-7
  (tolerance 5e-5), nu=0.0021126698814047397. Disabled injection gives exactly zero
  input. The default preserves the prior scalar/budget/velocity/probe results.
- This snapshot retains negative damping; method selection and stochastic RK3
  integration belong to change 5. No new GPU workspace or timing region is added.
- Validation executed on 2026-11-06 in AGENTS.md order: N=32 smoke `56015053`
  COMPLETED (36 s), followed by N=512 production `56018547` COMPLETED (3:57).
  Smoke: gboe0007, one RTX6000 GPU shared by two compute ranks, one CPU/rank,
  4000 MiB/CPU. Partition and I/O correctness fixtures oversubscribe explicitly.
  An unchanged committed baseline ran on the same allocation; no cross-device
  exact-FFT assumption is made. Optional OpenIB device-init warnings were logged;
  successful intranode transport completed all MPI tests, not a network benchmark.
- Production: gvqc0002, two V100 GPUs, two compute ranks, six CPUs/rank,
  3800 MiB/CPU, `mpirun --bind-to none`, HIT_IO_RANKS=0 and OMP_NUM_THREADS=1.
  N=512, RES=2, CFL=0.5, forcing_kf=2, max_steps=50, time=0.1, scalar/spectrum/
  budget cadence 5, 256 probes every step and timing warmup 10. Ground-truth run
  additionally uses original full ISO512 inputs and scalar cadence 1.
- CMake Release, CUDA architecture 70, HIT_BUILD_STATISTICS_TESTS=ON, NVTX off.
  N=32 on/off/GPU-event variants compile and run. N=512 uses host timing for
  changes 2-4 and all three variants for change 5. Modules: gcc/11.5.0-z7mc,
  cuda/12.9.1-rccb, openmpi/4.1.8-6xzv and its HDF5/1.14.6-kega module.
  Per-stage configurations/build logs/manifests describe actual builds; shared
  CMake cache copies taken at collection describe the final cache only.
- Default direct-mode scalar/budget CSVs, full state and probes exactly reproduce
  the prior symmetry baseline. Maximum production spectrum difference from that
  baseline is 4.3368086899420177e-19; tolerance rtol=1e-12, atol=1e-14.
  First-50 legacy scalar/budget column strings and every probe sample match the
  read-only `gound_truth/run-55580608/output` copies exactly; spectra pass that
  same tolerance. Matching initial undefined budget NaNs compare as strings.
  HDF5 equality is per-dataset, not whole-container byte identity.
- Reproduction/evidence: `runs/forcing-split-20261106/` locally and
  `/work/scratch/jw75jula/hit-forcing-split-20261106` remotely contain snapshot
  `two`, source/binary hashes, configs, logs and comparison summaries.
  `bash env.sh two build32`; `sbatch ... job.sh two smoke`; after COMPLETED
  plus its PASSED marker, `bash env.sh two build512`; `sbatch ... job.sh two production`.
  Builders serialize through .build.lock and tests run copied per-stage binaries.
  All smoke/production assertions passed. No run directories or ground truth
  belong to this commit; Jannis's work is recorded here, not in Paul's file.

## Preserve forcing metadata and diagnostic histories in checkpoints (change 3; recorded 2026-11-09)

- Commit subject: `Preserve forcing metadata and diagnostic histories in checkpoints`. Isolated snapshot `three`;
  source SHA256 matches the completed cluster build/test snapshot.
- Store version-1 forcing settings and sampled budget/turnover histories as a
  named scalar HDF5 compound record in full/reduced final outputs and synchronous
  and asynchronous checkpoints. Capture plain values with each async command;
  dedicated writers do not consult subsequently mutated live histories.
- Restore the preceding sample and accumulations for an unchanged continuation.
  This fixes the diagnostic-history reset observed during the symmetry-only
  restart tests. This intermediate snapshot integrates negative damping only
  and rejects changed settings; the following policy change permits new experiments.
- Before H5Dread require a scalar compound record, every required named member,
  correct numeric class/width/precision/signedness and history array lengths 8/3.
  Validate supported settings, flags and finite histories. Missing metadata is
  explicitly a legacy/new accumulation segment, with a warning.
- N=32 6 versus 3+3 steps and N=512 50 versus 25+25 reproduce complete velocity,
  clock/nu/counter, forcing metadata and every scalar/budget history exactly.
  Concatenated probe datasets are exact; spectra pass the recorded tolerance.
  N=32 one/two dedicated I/O-rank cases reproduce the final state/metadata exactly.
- Negative fixtures reject missing seed, multiple array records, wrong seed type,
  short budget array, unsupported version, invalid initialization flag and NaN
  history. Strict changed-power/cutoff rejection and legacy restart also pass.
  Fixtures modify copies of generated checkpoints; ground truth is read-only.
- No full-volume GPU storage is added; metadata is host state and a small HDF5
  record. Reduced output still has its existing approximate velocity semantics;
  exact restart claims here concern full checkpoints.
- Validation executed on 2026-11-06 in AGENTS.md order: N=32 smoke `56015536`
  COMPLETED (29 s), followed by N=512 production `56018580` COMPLETED (5:44).
  Smoke: gboe0007, one RTX6000 GPU shared by two compute ranks, one CPU/rank,
  4000 MiB/CPU. Partition and I/O correctness fixtures oversubscribe explicitly.
  An unchanged committed baseline ran on the same allocation; no cross-device
  exact-FFT assumption is made. Optional OpenIB device-init warnings were logged;
  successful intranode transport completed all MPI tests, not a network benchmark.
- Production: gvqc0002, two V100 GPUs, two compute ranks, six CPUs/rank,
  3800 MiB/CPU, `mpirun --bind-to none`, HIT_IO_RANKS=0 and OMP_NUM_THREADS=1.
  N=512, RES=2, CFL=0.5, forcing_kf=2, max_steps=50, time=0.1, scalar/spectrum/
  budget cadence 5, 256 probes every step and timing warmup 10. Ground-truth run
  additionally uses original full ISO512 inputs and scalar cadence 1.
- CMake Release, CUDA architecture 70, HIT_BUILD_STATISTICS_TESTS=ON, NVTX off.
  N=32 on/off/GPU-event variants compile and run. N=512 uses host timing for
  changes 2-4 and all three variants for change 5. Modules: gcc/11.5.0-z7mc,
  cuda/12.9.1-rccb, openmpi/4.1.8-6xzv and its HDF5/1.14.6-kega module.
  Per-stage configurations/build logs/manifests describe actual builds; shared
  CMake cache copies taken at collection describe the final cache only.
- Default direct-mode scalar/budget CSVs, full state and probes exactly reproduce
  the prior symmetry baseline. Maximum production spectrum difference from that
  baseline is 1.7347234759768071e-18; tolerance rtol=1e-12, atol=1e-14.
  First-50 legacy scalar/budget column strings and every probe sample match the
  read-only `gound_truth/run-55580608/output` copies exactly; spectra pass that
  same tolerance. Matching initial undefined budget NaNs compare as strings.
  HDF5 equality is per-dataset, not whole-container byte identity.
- Reproduction/evidence: `runs/forcing-split-20261106/` locally and
  `/work/scratch/jw75jula/hit-forcing-split-20261106` remotely contain snapshot
  `three`, source/binary hashes, configs, logs and comparison summaries.
  `bash env.sh three build32`; `sbatch ... job.sh three smoke`; after COMPLETED
  plus its PASSED marker, `bash env.sh three build512`; `sbatch ... job.sh three production`.
  Builders serialize through .build.lock and tests run copied per-stage binaries.
  All smoke/production assertions passed. No run directories or ground truth
  belong to this commit; Jannis's work is recorded here, not in Paul's file.

## Support changed forcing experiments on restart (change 4; recorded 2026-11-09)

- Commit subject: `Support changed forcing experiments on restart`. Isolated snapshot `four`;
  source SHA256 matches the completed cluster build/test snapshot.
- Treat admissible changed forcing controls as a new experiment: warn with
  old/new values, preserve saved absolute clock/counter and velocity, and reset
  sampled accumulators. Unchanged continuations keep their histories. Accept
  changed-power viscosity only under the retained old/new power-to-viscosity law;
  incompatible viscosity/layout/metadata remains an error.
- Before a new experiment writes output, guard diagnostics, final fields, timing
  and restart counter paths. Require a checkpoint directory separate from the
  parent's after canonical/lexical resolution. lstat detects existing files and
  aliases even when fopen-for-read would not. Per-file checkpoint collision
  guards remain in place. This closes the previously recorded counter/directory gap.
- N=32 and N=512 changed-power and changed-cutoff runs warn, keep the parent time
  and counter, reset accumulation and reproduce an independent identical replay
  exactly. Existing unchanged full-restart and asynchronous metadata checks pass.
- N=32 counter, identical checkpoint directory, symlink alias and non-existing
  child/.. directory aliases all reject without changing parent counter or
  checkpoint bytes. An incompatible copied viscosity is rejected. These are
  configuration safety checks, not evidence of long-term flow stationarity.
- Validation executed on 2026-11-06 in AGENTS.md order: N=32 smoke `56015742`
  COMPLETED (34 s), followed by N=512 production `56018606` COMPLETED (6:22).
  Smoke: gboe0007, one RTX6000 GPU shared by two compute ranks, one CPU/rank,
  4000 MiB/CPU. Partition and I/O correctness fixtures oversubscribe explicitly.
  An unchanged committed baseline ran on the same allocation; no cross-device
  exact-FFT assumption is made. Optional OpenIB device-init warnings were logged;
  successful intranode transport completed all MPI tests, not a network benchmark.
- Production: gvqc0002, two V100 GPUs, two compute ranks, six CPUs/rank,
  3800 MiB/CPU, `mpirun --bind-to none`, HIT_IO_RANKS=0 and OMP_NUM_THREADS=1.
  N=512, RES=2, CFL=0.5, forcing_kf=2, max_steps=50, time=0.1, scalar/spectrum/
  budget cadence 5, 256 probes every step and timing warmup 10. Ground-truth run
  additionally uses original full ISO512 inputs and scalar cadence 1.
- CMake Release, CUDA architecture 70, HIT_BUILD_STATISTICS_TESTS=ON, NVTX off.
  N=32 on/off/GPU-event variants compile and run. N=512 uses host timing for
  changes 2-4 and all three variants for change 5. Modules: gcc/11.5.0-z7mc,
  cuda/12.9.1-rccb, openmpi/4.1.8-6xzv and its HDF5/1.14.6-kega module.
  Per-stage configurations/build logs/manifests describe actual builds; shared
  CMake cache copies taken at collection describe the final cache only.
- Default direct-mode scalar/budget CSVs, full state and probes exactly reproduce
  the prior symmetry baseline. Maximum production spectrum difference from that
  baseline is 1.7347234759768071e-18; tolerance rtol=1e-12, atol=1e-14.
  First-50 legacy scalar/budget column strings and every probe sample match the
  read-only `gound_truth/run-55580608/output` copies exactly; spectra pass that
  same tolerance. Matching initial undefined budget NaNs compare as strings.
  HDF5 equality is per-dataset, not whole-container byte identity.
- Reproduction/evidence: `runs/forcing-split-20261106/` locally and
  `/work/scratch/jw75jula/hit-forcing-split-20261106` remotely contain snapshot
  `four`, source/binary hashes, configs, logs and comparison summaries.
  `bash env.sh four build32`; `sbatch ... job.sh four smoke`; after COMPLETED
  plus its PASSED marker, `bash env.sh four build512`; `sbatch ... job.sh four production`.
  Builders serialize through .build.lock and tests run copied per-stage binaries.
  All smoke/production assertions passed. No run directories or ground truth
  belong to this commit; Jannis's work is recorded here, not in Paul's file.

## Couple fixed-step Alvelius forcing to RK3 (change 5; recorded 2026-11-09)

- Commit subject: `Couple fixed-step Alvelius forcing to RK3`. Isolated snapshot `five`;
  source SHA256 matches the completed cluster build/test snapshot.
- Select negative_damping (compatibility default) or alvelius at startup.
  Parse validated band/peak/width, numeric uint64 or RANDOM forcing seed, and the
  shared power. Resolve RANDOM once on rank zero and broadcast it; unchanged
  RANDOM continuation restores the checkpoint key. Retain direct startup symmetry
  as required for Alvelius and the separately committed periodic repair schedule.
- Generate from the unshifted starting velocity after actual dt/end-time clipping.
  Hold one realization fixed and add it to each freshly evaluated unshifted RK3
  RHS. Pass Cf=0 for Alvelius, removing its negative-damping CFL/Cf restriction;
  retain advective/viscous limits and the negative-damping timestep policy.
- Reuse compact mode/force/status/reduction buffers. No force-volume field, extra
  FFT or stage MPI exchange is introduced. At the existing budget cadence sample
  <u_n.f_n>+dt/2*<f_n^2> from stored float coefficients and reduce its scalar globally.
  Reuse existing sampled/trapezoidal budget columns. This estimator is not an
  exact attribution of force work in coupled nonlinear/viscous RK stages.
- Check input fields before projection and full evolved fields in the projection
  kernel; enqueue and numerical status errors abort before accepting a step or
  publishing its checkpoint. Separate optional generation, application,
  production, scalar D2H and completion-wait timings use the existing async-event
  framework; disabled instrumentation compiles away. Report maxima and ranks.
- N=32 alternate band/peak/width/power, disabled force, rest, invalid configuration,
  numeric/RANDOM restart and changed experiments pass. Old configurations missing
  new controls retain legacy defaults. Accepted endpoint-clipped dt is checked.
  A four-compute-rank case covers empty forced slabs. An unforced-mode NaN is
  detected through the actual controller-owned projection status at N=32/N=512.
- Isolated true RK coefficients give relative dt*f error 5.54292181e-8 (N=32)
  and 5.18898896e-8 (N=512), and force-only energy errors 5.66107476e-8 and
  7.66078223e-8 (tolerance 1e-6). N=512 sampled Alvelius production maximum
  error is 5.551149766525043e-7 (tolerance 5e-5), in all timing variants.
- N=512 Alvelius 50 versus 25+25 is exact for full velocity, forcing metadata,
  scalar and budget histories; N=32 numeric/RANDOM and asynchronous restarts pass.
  Timing-on/off/GPU-event and host-staged/CUDA-aware MPI comparisons are exact
  for scalar/budget/state/probes; spectra differ by at most 8.673617379884035e-19.
- Production timing controls have identical inputs, rank/GPU placement and output
  cadence. Whole-process Alvelius on/off/GPU-event = 100.300423 / 98.680826 /
  99.558645 s, apparent instrumentation overhead +1.641% / +0.890% versus off.
  These are single sequential observations, not a robust speedup benchmark.
  Communicator maximum rk_step = 1887.24439 ms/call (host timing) and
  1886.82756 ms/call (GPU-event build), rank 1 in both.
- GPU-event region maxima: generation 0.013184 ms/call (rank 1), application
  0.008782 ms/call (rank 0, three applications per step), sampled production
  0.007936 ms/call (rank 0), status D2H 0.009088 ms/call (rank 1). CPU completion
  wait is 41.4651 ms/call (rank 1), including queued GPU work rather than just
  copying status; overlapped regions are not additive.
- Phase-shift random.c remains unchanged (legacy repeated seed 1000); varying,
  separately seeded phase shifts remain a separate deferred implementation.
  No long-run stationarity, stochastic third-order accuracy or timestep-sensitivity
  conclusion follows from these short tests.
- Validation executed on 2026-11-06 in AGENTS.md order: N=32 smoke `56016057`
  COMPLETED (1:09), followed by N=512 production `56018814` COMPLETED (17:03).
  Smoke: gboe0007, one RTX6000 GPU shared by two compute ranks, one CPU/rank,
  4000 MiB/CPU. Partition and I/O correctness fixtures oversubscribe explicitly.
  An unchanged committed baseline ran on the same allocation; no cross-device
  exact-FFT assumption is made. Optional OpenIB device-init warnings were logged;
  successful intranode transport completed all MPI tests, not a network benchmark.
- Production: gvqc0002, two V100 GPUs, two compute ranks, six CPUs/rank,
  3800 MiB/CPU, `mpirun --bind-to none`, HIT_IO_RANKS=0 and OMP_NUM_THREADS=1.
  N=512, RES=2, CFL=0.5, forcing_kf=2, max_steps=50, time=0.1, scalar/spectrum/
  budget cadence 5, 256 probes every step and timing warmup 10. Ground-truth run
  additionally uses original full ISO512 inputs and scalar cadence 1.
- CMake Release, CUDA architecture 70, HIT_BUILD_STATISTICS_TESTS=ON, NVTX off.
  N=32 on/off/GPU-event variants compile and run. N=512 uses host timing for
  changes 2-4 and all three variants for change 5. Modules: gcc/11.5.0-z7mc,
  cuda/12.9.1-rccb, openmpi/4.1.8-6xzv and its HDF5/1.14.6-kega module.
  Per-stage configurations/build logs/manifests describe actual builds; shared
  CMake cache copies taken at collection describe the final cache only.
- Default direct-mode scalar/budget CSVs, full state and probes exactly reproduce
  the prior symmetry baseline. Maximum production spectrum difference from that
  baseline is 1.7347234759768071e-18; tolerance rtol=1e-12, atol=1e-14.
  First-50 legacy scalar/budget column strings and every probe sample match the
  read-only `gound_truth/run-55580608/output` copies exactly; spectra pass that
  same tolerance. Matching initial undefined budget NaNs compare as strings.
  HDF5 equality is per-dataset, not whole-container byte identity.
- Reproduction/evidence: `runs/forcing-split-20261106/` locally and
  `/work/scratch/jw75jula/hit-forcing-split-20261106` remotely contain snapshot
  `five`, source/binary hashes, configs, logs and comparison summaries.
  `bash env.sh five build32`; `sbatch ... job.sh five smoke`; after COMPLETED
  plus its PASSED marker, `bash env.sh five build512`; `sbatch ... job.sh five production`.
  Builders serialize through .build.lock and tests run copied per-stage binaries.
  All smoke/production assertions passed. No run directories or ground truth
  belong to this commit; Jannis's work is recorded here, not in Paul's file.

- Longer-run follow-up: the
  [Alvelius production run](jannis_test_runs.md#alvelius-production-20261113),
  [continuation](jannis_test_runs.md#alvelius-continuation-20261113) and
  [180k stationarity/spectral assessment](jannis_test_runs.md#alvelius-stationarity-analysis-20261116)
  are recorded separately. These are production/statistical studies, not
  substitutes for the directly related solver regressions above.

## Add directional spatial velocity correlations (2026-11-11; accepted 2026-11-13)

- Intended commit subject: `Add optional directional spatial velocity correlations`.
  Implementation is in the working tree; no commit or push requested.
- Added independent application.directional_correlation enabled/every/file and
  spectrum_file settings, default off. Enabled snapshots write signed 1D power
  spectra and all nine component/axis covariance and normalized curves; inverse
  FFTs run inside the solver. Physical-space sampling/fields are not modified.
- Spectral x slabs use IGLOBAL; omitted RFFT partners go into mirrored signed
  bins. COMPUTE_COMM reduction gives rank zero complete contiguous length-N
  vectors before batched local inverse cuFFT. No transform uses a partial slab.
  Means are excluded via the full zero mode, not by deleting directional DC.
- Persistent O(N) histograms/FFT buffers avoid sample-time allocations. At N=512,
  partials are 2.25 MiB/rank, with 36 KiB local GPU powers and 36 KiB pinned powers;
  root adds 72 KiB complex GPU and pinned output each plus cuFFT workspace.
  Disabled settings do not allocate or execute the diagnostic. File creation is
  exclusive, output-root aware and included in changed-experiment path guards;
  restart samples use absolute counters with fresh output paths, no accumulators.
- Timers separate correlation orchestration, MPI, host visibility wait and output;
  optional asynchronous CUDA events separate kernels, local iFFT, H2D and D2H.
  Disabled timing compiles away; all reports retain communicator rank maxima.
- Validation prepared in runs/directional-correlation-20261111 and cluster
  /work/scratch/jw75jula/hit-directional-correlation-20261111. Source SHA256 manifest
  and configs accompany the jobs. N=32 solver/analytic-test compilation passed
  (gcc 11.5.0, CUDA 12.9.1, OpenMPI 4.1.8, HDF5 1.14.6, Release, CUDA arch 70).
  Smoke job 56207811 is queued: one NVIDIA GPU, two compute ranks, one CPU/rank,
  4000 MiB/CPU, 15-minute limit; analytic partitions 1/2/4 share that GPU for correctness only.
  GPU execution has NOT passed yet. N=512 must wait for this smoke to pass.
- Planned checks: both forcing methods; independent flag/cadence; all timing
  builds; asynchronous IO communicator; unchanged restart; malformed configs;
  disabled/enabled preservation against 7da1c86; NumPy/direct spatial reference;
  original run-55580608 first50 scalar/budget/probe exactness and spectrum
  rtol=1e-12, atol=1e-14. No measured overhead or numerical-validation claim yet.
- All three final N=32 variants (timing off/on/GPU-event) compile successfully;
  no N=512 build/run has executed. CPU-only Fourier identity checks at N=16/32
  agree with direct periodic products to maximum 4.440892098500626e-16; this
  verifies the derivation, not CUDA/MPI execution. Production job 56207940 is
  queued afterok:56207811 and also requires smoke-passed.txt before it builds or
  executes N=512. It requests two V100s, two compute ranks, six CPU/rank and
  3800 MiB/CPU, 30 minutes. At 15:57 CET Slurm estimates 16:27 for smoke (subject
  to change); production remains dependency-blocked. Numerical validation and
  overhead measurements remain pending. Original two-turnover jobs are unchanged.
- Validation update (2026-11-11, 16:44 CET): smoke 56207811 failed after 6 s
  on gaoc0003 before the solver ran: the compute-node module search tree did
  not expose the recorded GCC/CUDA/OpenMPI/HDF5 modules. No numerical test
  executed. Dependent production 56207940 was cancelled without execution.
  Validation launchers now select the build's generic RHEL9 module tree
  /shared/spmodules_2026_01/linux-rhel9-x86_64/Core, bypass stale Lmod caches,
  and require nvd&avx512 nodes matching the previously validated platform.
  Replacement smoke 56210962 and production 56210963 (afterok:56210962) are
  queued. Numerical validation remains pending; no solver source changed
  in response to this environment failure. The long forcing runs are untouched.
- Validation update (2026-11-12): replacement smoke 56210962 failed before
  numerical execution on ghqd0002 (11 s): cmake is installed on the login node
  but absent from the compute-node system PATH. Modules now explicitly include
  cmake/3.31.9-btkq and gmake/4.4.1-go4y; CMake receives the resolved shared make
  executable rather than the cached login-node /usr/bin/gmake path. Solver
  source/compile flags are unchanged. Production 56210963 was cancelled without
  execution. Requeued smoke 56242055 and afterok-dependent V100 production
  56242056; numerical validation is still pending, not passed.
- N=32 GPU validation PASSED (job 56242055, gboe0005, RTX6000). All
  timing variants built on the allocation with explicit CMake/gmake modules.
  Analytic CUDA/MPI fixture passed on 1/2/4 shared-GPU ranks; both forcing methods,
  default-off and absent group, independent cadence/other-diagnostics-off,
  asynchronous IO and continuous versus resumed state checks passed. Scalar
  and budget CSVs, full state/metadata and probes were exact against the same-
  allocation 7da1c86 baseline; spectra satisfied rtol=1e-12 atol=1e-14.
  Every exported signed spectrum and real covariance curve matched NumPy;
  direct physical-product maximum errors: 3.552713678800501e-15 (negative damping)
  and 7.993605777301127e-15 (Alvelius). Imaginary inverse residuals up to
  1.1841535907386458e-7 reflect evolved float conjugacy errors and are reported
  separately; exported real covariance agrees with direct physical products.
  N=512 production 56242056 is now eligible but pending priority; it has NOT
  passed. Required full validation remains incomplete. Evidence downloaded to
  runs/directional-correlation-20261111/smoke-summary.json and validation log.

- Subsequent directly related validation (2026-11-13): JUPITER N32 smoke
  2879373 passed before the N512 campaign 2879457/resume2879599 completed.
  Release/arch90, GCC13.3, OpenMPI5.0.5, CUDA12.6, HDF51.14.5, Stages/2025;
  N512/RES2/CFL0.5, first50 steps, diagnostics every5 and probes every1,
  four GH200 compute ranks plus one CPU writer, NUMA-local binding,
  GPU-direct nonblocking pipeline/batch_peers1. Commands: bash build.sh 32;
  sbatch job.sh smoke; after its PASSED marker, bash build.sh 512;
  sbatch job.sh production (resume with HIT_VALIDATION_RESUME=cases512-1).
  Both forcing methods and all timing variants passed native preservation:
  scalar/budget/state/metadata/probes exact; shell spectra within the existing
  rtol1e-12/atol1e-14. Independent N512 power/covariance/rho maximum errors
  2.765e-14/6.218e-14/1.201e-14 passed unchanged reference tolerances.
- Historical readonly gound_truth/run-55580608 comparison retained the JUPITER
  versus V100 budget derivative/residual difference2.786e-12, exceeding the
  original strict tolerance; no reference or tolerance was changed. The user
  explicitly accepted the JUPITER results for commit d293766. This acceptance
  does not turn the historical-platform difference into an exact match.
- The related reference-reader fix validates complete float32 HDF5 datasets
  directly rather than relying on a truncated h5dump export; N32 references
  were rechecked and a complete N512 scratch export matched exactly.
  Full commands, hashes, errors and chronology are retained in
  [reader/test follow-up](jannis_test_runs.md#correlation-validation-follow-up-20261113),
  [JUPITER validation](jannis_test_runs.md#correlation-jupiter-validation-20261113)
  and [acceptance](jannis_test_runs.md#correlation-validation-acceptance-20261113);
  original evidence is in runs/jupiter-correlation-20261113.

## Add independent rolling restart and snapshot intervals (2026-11-13; validated on JUPITER)

- Intended commit subject: `Separate rolling restarts from retained snapshots`.
  User requested implementation and AGENTS.md validation on JUPITER only;
  no commit/push or change to pending Lichtenberg runs is requested.
- Added checkpoints.overwrite/file (defaultfalse; numbered behavior preserved),
  snapshots.enabled/every/directory (defaultoff), independent absolute completed-
  step schedules. Snapshot format inherits checkpoints.reduced, preserving full
  exact and reduced approximate checkpoint schemas. Legacy snapshots checkpoint
  aliases remain supported unless the new enabled key identifies the new group.
- Shared synchronous/one-writer/four-writer publication: reserve fresh exclusive
  .tmp, write once, close HDF5, link retained snapshot if coincident, then rename
  rolling restart or exclusively publish numbered output. Future rolling updates
  replace the name, never mutate an inode shared with an old snapshot. No extra
  FFT/GPU buffer or second capture when schedules coincide, including final step.
  Added output collision checks and changed-experiment rolling/snapshot guards.
  Failures retain the previous restart before publication; same-filesystem hard
  links required for coincident saves. Disk timing includes link/rename work.
- All N32 timing off/on/GPU builds and production-helper filesystem fixture
  compile on JUPITER (same Release/arch90 GCC13.3/OpenMPI5.0.5/CUDA12.6/HDF51.14.5
  stack as accepted correlation tests). Job2881249 queued for N32; N512 not yet
  built/submitted. Numerical correctness remains pending until tests complete.
- Isolated root /e/scratch/training2659/weckesser1/hit-checkpoint-retention-20261113;
  local evidence/launchers runs/checkpoint-retention-20261113. Source manifests
  SHA256 recorded; reference executable from accepted d293766 source snapshot.
  Four fixed GH200 compute ranks; compare zero/one/four NUMA-bound CPU writers,
  GPU-direct nonblocking exchange, batch_peers1. Each stage requests15min on one
  288-core node in booster/training2659 (maximum72 core-hours per stage).
- Tests planned: N32 first; N512 first50 only after smoke passes; both forcing
  methods, all timing variants, full/reduced formats, independent/snapshot-only/
  numbered/default output, periodic/final coincidence capture counts, inode
  preservation, existing snapshot/stale temporary/configuration failures, exact
  full restart and unchanged approximate-format restart continuation. Historical
  run-55580608 comparison remains readonly and separately reports previously
  accepted JUPITER/V100 rounding differences without loosening tolerances.

- Validation COMPLETED in the required order on JUPITER only. N32 job2881249
  completed292s/23.36 core-hours; only then build.sh512 and N512 job2881441,
  completed478s/38.24 core-hours. Both exit0:0; total61.60 core-hours. N32 has32
  simulation cases plus3 filesystem-helper cases; N512 has30 simulation cases
  plus the same3 helper cases. Every storage/numerical assertion passed.
- Validated both forcing methods with writer counts0/1/4; numbered defaults
  versus unchanged d293766 executable; rolling restarts with independent snapshots;
  snapshots-only output; numbered-plus-snapshot hard links; final-step coincidence;
  reduced/full storage; timing off/on/GPU; malformed config and output collision
  errors; legacy snapshots aliases. Scalar/budget CSVs, final state/forcing metadata,
  probe datasets and every retained full/reduced checkpoint dataset match exactly.
  Directional/shell CSVs pass their existing documented tolerances; exact maximum
  observed errors are retained in runs/checkpoint-retention-20261113/result.json.
- Capture counts equal the union of due completed steps (including a forced final
  restart); same-step restart/snapshot files have the same inode, not copied data.
  Later rolling replacements leave earlier snapshots equal to baseline checkpoints.
  Fixture verifies no unlinked restart inode is retained by another filename after
  replacement; unpublished new writes and collision errors preserve the old restart.
- Full restart continuation is exact versus uninterrupted state, concatenated
  scalar/budget rows, probe series and tolerance-checked shell/directional outputs.
  Reduced restart continuation matches the unchanged old reduced-format restart
  exactly, including state/statistics/probes; this preserves the existing approximate
  reconstruction and does NOT make reduced restarts exact versus full checkpoints.
- Historical readonly run-55580608 first50 comparison repeats IDENTICALLY the
  previously user-accepted JUPITER/V100 setup differences (every maximum-error
  value checked against the previous correlation production-summary.json).
  Scalar columns/shells pass1e-12/1e-14; budget derivative/residual2.785327524e-12
  exceeds the original strict tolerance, as before. Current-versus-unchanged native
  JUPITER output is exact. No tolerance/reference normalization and no new historical
  discrepancy. User explicitly chose JUPITER validation and previously accepted
  these exact unchanged platform differences; storage checks pass under that
  acceptance. This record does not relabel the historical result as byte-exact.
- Commands: ssh jupiter 'cd /e/scratch/training2659/weckesser1/hit-checkpoint-retention-20261113;
  bash build.sh 32'; sbatch job.sh smoke;
  after smoke-passed.txt: bash build.sh 512; sbatch job.sh production.
  Job script records modules/hardware/CPU placement and source hashes, then runs
  tests/checkpoint_retention_test.py with --n 32 and then --n 512,
  --exe/--off-exe/--gpu-exe/--baseline-exe/--publication-exe, --template,
  --rank-launch, --output, and N512 --ground-template/--ground-truth.
  Executed full commands are retained in job.sh and all per-case run.conf files.
- CPU/GPU/compiler/build layout is recorded above and in the manifest/compile logs:
  four GH200s, four compute ranks, zero/one/four paired Grace CPU writers, Release,
  NSS32 then512, RES2, arch90, all three timing variants, statistics testsON,
  NVTXoff; Stages2025 GCC13.3/OpenMPI5.0.5/CUDA12.6/HDF51.14.5/CMake3.30.3.
- Short N512 matched default controls (warmup0,50steps,one writer,every5) show
  old/new RK44.0941/43.7303ms ND (max rank1),44.4009/44.3195ms Alvelius (rank1/2).
  Alvelius rolling+snapshots,4 writers:44.5279ms/step (rank1), capture2.40657ms
  (rank1), network25.1370ms (rank2), disk90.2159ms (rank1). Timing-on/off/GPU
  launch-to-exit12.0111/12.0501/12.1105s: -0.32% on/off and +0.50% GPU/off,
  within short-run launch/I/O noise. These include cold-step effects (warmup0
  needed to count every capture); they are not a sustained-performance claim.
  Overlapping regions must not be added. Rank maxima/responsible ranks are in CSVs.
- Evidence downloaded in runs/checkpoint-retention-20261113: all source/build
  manifests, compile logs, configs, helper/solver logs, scalar/spectral/correlation
  and timing CSVs, accounting and summaries. Full test HDF5 fields/checkpoints remain
  on isolated JUPITER scratch. Earlier unrelated documentation/user files preserved.
- Following the user's explicit instruction, commit and push this single storage
  behavior with these tests/docs before submitting the separate production run.


- Additional I/O follow-up: a completed
  [one-versus-four-writer benchmark](jannis_test_runs.md#checkpoint-writer-comparison-20261113)
  and subsequent [test-field cleanup](jannis_test_runs.md#test-snapshot-cleanup-20261113)
  are recorded separately. The storage implementation and its required
  correctness/restart validation remain documented above.

## Add independent full-grid one-point velocity PDFs (2026-11-16)

- Behavioral commit subject: `Add configurable full-grid velocity PDFs`.
  Implements the user's full-grid choice,
  replacing the earlier proposed spatial subset for this diagnostic. Existing
  unrelated working-tree changes and earlier analysis records are preserved.
- New runtime `application.velocity_pdf` group: `enabled=false` by default,
  `every=100`, `file="statistics/velocity_pdf.csv"`. Missing group is disabled.
  Enabled mode requires an explicit positive integer cadence and filename;
  malformed/unknown settings and collisions with other output files abort with
  an error. The exclusive-create output requires a fresh filename/root for each
  restart segment rather than silently truncating or appending duplicate samples.
- Counts all N^3 physical points for each of u/v/w once per selected full step,
  in the first nonlinear RHS immediately after the last velocity inverse FFT.
  Uses the existing physical y-slab layout, skipping the two padded z floats per
  row and dividing raw C2R values by N^3. This is the solver's phase-shifted
  lattice: fractional translation can change finite-grid histogram counts;
  this is not interpolation to the fixed Eulerian probes. No extra FFT, field
  copy, RNG consumption, or change to the state/forcing is introduced. RK3 is
  the supported production path; the compiled legacy RK2 call site is wired
  consistently but is not exposed as a selectable integrator or runtime-tested.
- Fixed common raw-velocity bounds [-12,12] with 256 nonuniform bins: 48 over
  [-12,-4], 160 over [-4,4], 48 over [4,12], widths 1/6, 0.05, 1/6 respectively.
  Left-inclusive/right-exclusive intervals, with +12 included in the final bin.
  Canonical double rational edges and edge-roundoff correction keep CPU/GPU bin
  definitions consistent. No instantaneous mean/RMS rescaling is performed.
- Save each sample separately for physical-time-weighted postprocessing:
  `step,time,dt,component,bin,bin_left,bin_right,count,pdf,total,underflow,overflow,nonfinite`.
  Absolute completed-step cadence; sample refers to the state before advancing
  that step and records its accepted/clipped dt. No synthetic final-state sample.
  uint64 counts; density=count/(N^3*actual bin width), including tail mass in the
  denominator. Under/overflow counts are retained and repeated on each component
  row; sum them only once per component/sample. Nonfinite physical values cause
  an error. Histogram plus tail/nonfinite counts must equal N^3 per component.
  Existing scalar/probe cadence is independent. Temporal pooling is not added.
- Persistent GPU buffers allocated once, reused and freed at shutdown: 256*777*8
  partial bytes +777*8 final bytes =1,597,512 bytes/GPU (~1.524 MiB), plus6,216
  pinned host bytes/rank and two synchronization events. Each histogram block
  uses6,216 shared bytes. Runtime/event bookkeeping and optional timing-event
  pool storage are additional. Disabled mode creates no PDF buffers/file/kernels.
- Shared 64-bit per-block atomics and a second small reduction produce777
  counters/rank; async D2H copies6,216 bytes on the existing transfer stream.
  Host waits only for MPI visibility, then one MPI_SUM on COMPUTE_COMM writes
  the global sample on compute rank0. Reuses existing CPU statistics-writing
  convention; this task does not offload statistics to the four field writers.
- Timing regions separate GPU histogram/reduction, GPU D2H, CPU enqueue, CPU D2H
  enqueue, host wait, MPI reduction and CSV output. GPU intervals use asynchronous
  CUDA events; no synchronization is introduced solely to read timers. Regions
  use existing maximum/rank reduction and compile away in timing-disabled builds.
  Inclusive diagnostics/RHS and overlapped regions must not be summed.
- Validation driver: `tests/validate_velocity_pdf.py`; analytic CUDA/MPI fixture:
  `tests/velocity_pdf_test.cu`; instructions: `tests/VELOCITY_PDF_TEST.md`.
  JUPITER working/provenance directory:
  `/e/scratch/training2659/weckesser1/hit-velocity-pdf-20261116`, local operational
  copy `runs/jupiter-velocity-pdf-20261116`. Base HEAD4b31d10 plus the recorded
  feature-only overlay, excluding unrelated working-tree/user files. Read-only
  regression source remains `gound_truth/run-55580608` (JUPITER copy in sibling
  `hit-correlation-20261113/ground-truth`). No reference data changed.
- Build commands: `source modules.sh; bash build.sh 32`,
  `sbatch job.sh smoke`, `source modules.sh; python3 postcheck.py smoke`, then
  `bash build.sh 512` and `sbatch job.sh production`. CMake uses
  `-DHIT_CONFIG_FILE=build-config-N-MODE.conf -DHIT_BUILD_STATISTICS_TESTS=ON
  -DCMAKE_CUDA_ARCHITECTURES=90 -DCMAKE_BUILD_TYPE=Release`; targets hitMPI and
  velocity_pdf_test. Three config/build modes: timing CPU on/GPU off, CPU+GPU on,
  and timing entirely off. Compiler/configs, source archive, binary SHA256s,
  module versions, hardware topology, Slurm allocation and exact configs retained.
- Placement: training2659/booster, one exclusive GH200 node, four compute MPI
  ranks/GH200 GPUs and four CPU writer ranks, one writer on each GPU's local
  Grace CPU/NUMA domain; `HIT_IO_RANKS=4`, `OMP_NUM_THREADS=1`,
  `mpirun --bind-to none --oversubscribe -np 8 rank-launch.sh hitMPI`.
  Topology-discovered affinity uses separate local compute/writer cores.
- N32 smoke job2940451 PASSED before building N512: one/four-rank exact analytic
  counts for every edge/neighboring float, padding poisoned with NaNs, real
  nonfinites, outliers, constants, component separation and buffer reuse. Both
  forcing methods against old binaries, explicit disabled PDFs, enabled PDFs, all three timing
  builds, cadence3/5, invalid zero/missing cadence and output collision checked.
  Native flow/budget, probes and full checkpoints/snapshots exact; spectra and
  directional outputs pass existing tolerances. Split25+25 vs continuous50 state
  and PDF counts/clocks exact. Count conservation/density and scalar-moment
  bounds passed. Phase-aware independent double SciPy FFT of saved step25:
  v/w counts exact; u differs by at most one point/bin (CDF3.05176e-5), all
  classification differences within3.13e-6 velocity of a bin edge. Exact backend
  reference remains bit-identical; this separate FFT cross-check is approximate.
- N512 first job2940536 passed exact one/four-rank backend tests and native
  negative-damping state/probe/flow/budget comparisons, then stopped on a new
  scalar-versus-PDF moment check at step0. Historical legacy symmetry does not
  repair the fresh input at startup, so its spectral variances differ from the
  actual physical C2R field before its first update. Recorded spectral second
  moments u/v/w=2.04173961/1.29164200/1.36804493 versus PDF-enforced bounds
  [1.91561923,2.03266826]/[1.18524912,1.27557735]/[1.23910629,1.32991299].
  This is pre-existing: scalar outputs are byte-identical to the native old
  binary. Do not change initial fields, repair scheduling or historical truth
  as part of the PDF feature. The validator explicitly records this legacy
  step0 discrepancy; all later samples and production Alvelius moments must
  satisfy the original bounds. This adjustment changes a newly added test,
  not an existing ground-truth tolerance or solver behavior.
- N512 production numerical checks have passed in job2940562: both forcing
  methods against native old binaries, explicit and absent PDF groups, enabled
  mode, all timing variants, and split25+25 continuation. Field checkpoints,
  snapshots, scalar/budget CSVs and probes are exact; shell/directional outputs
  meet existing tolerances. Phase-aware independent double SciPy FFT of the
  full saved512^3 field: maximum bin-count differences u/v/w=11/13/12,
  maximum CDF errors7.451e-8/6.706e-8/6.706e-8. All differences fit near-edge
  classification ambiguity with velocity tolerances1.418e-5/1.385e-5/1.540e-5;
  exact backend/CPU tests still require exact uint64 equality.
- Historical V100 comparison retains the previously accepted JUPITER numerical
  differences without changing the existing rtol1e-12/atol1e-14: flow and shell
  spectra pass; maximum TKE error2.22045e-15, shell energy8.67362e-19. Budget
  derivative/residual max2.78533e-12 remains outside that strict tolerance, and
  is not called a byte-for-byte or strict historical-budget pass. Its complete
  CSV is byte-identical to the native old binary; this feature introduces no
  additional difference. All measured historical errors remain in JSON.
- N512 continuation job2940562 COMPLETED0,10m14s; first50-step numerical
  validation PASSED against native baselines with the explicitly recorded
  historical differences above. Maximum native differences: flow/budget0,
  shell spectrum1.735e-18, directional correlation8.882e-16, directional spectrum
  4.441e-16; all within unchanged existing tolerances. Historical probes:
  velocity/time/dt/step/phase_shift exact, positions max1.11022e-16. All feature
  numerical assertions, restart checks and benchmark invocations completed.
  The first stopped job2940536 is retained as an honest failed test attempt,
  not erased or described as a pass; its cause and test adjustment are above.
- Overhead configuration: N512/RES2/CFL0.5, Alvelius P1/seed1000/k_f2,
  restarting the same full step120000 field, GPU-direct/nonblocking pipelined
  transpose with batch_peers1, four GH200s/four local Grace writers, NVTX off.
  Existing flow/spectra/budget/directional outputs every5, probes every1,
  rolling full checkpoint every1000 and final, snapshots every5000. Identical
  source/compiler/placement/output cadence per pair; only PDF enabled differs.
  Three alternating on/off1000-step pairs, first10 steps excluded from timing:
  990 timed steps,9 timed PDF samples per enabled run (10 CSV samples total).
  Regression validation remains restricted to first50; these longer runs
  measure timing, not rejection based on later chaotic divergence.
- Mean timestep duration from compute-communicator maximum accumulated rk_step
  time/calls (responsible ranks retained in CSV): PDFs off38.602532ms,
  every100 on38.636285ms, difference0.033753ms/step. Paired overheads
  0.028976%,0.134914%,0.098477%; mean0.087456%, median0.098477%.
  These are short-run observations, not a precise universal overhead constant.
  No speedup claim and no averaging rank-zero-local results as the primary metric.
- PDF region means of each run's maximum-rank time/call: GPU histogram+block
  reduction1.589103ms (rank2 all3), GPU D2H0.025107ms (rank0), CPU kernel/timing
  enqueue0.124870ms (ranks3/1/0), CPU D2H enqueue0.005980ms (rank0), host wait
  0.004808ms (rank0), MPI0.017962ms (rank1), CSV output1.242236ms (rank0).
  Enqueue timings include optional event bookkeeping. Regions overlap or nest;
  their sum is not the critical-path or total timestep overhead.
- Dense cadence-one200-step pair (190 timed): off38.574492ms/step,
  on40.283989ms/step, +1.709497ms/+4.431678%. One pair, not a repeated
  performance confidence interval; shows that full-grid every-step sampling is
  measurable even though cadence100 overhead is small. Production sampling
  recommendation remains100, independently configurable from other diagnostics.
- Timing instrumentation controls used identical enabled-PDF/every1001000-step
  configs and placement. CPU-only timing max-rank rk_step38.361022ms; CPU+GPU
  timing38.636285ms (+0.717559% extra GPU event timing). Timing-disabled builds
  have no per-step instrumentation or timing CSV, so compare externally timed
  mpirun completion of ALL ranks for that control: off47.636330s, CPU-only on
  47.701362s (+0.136517%); CPU+GPU mean48.223618s (+1.232858% vs off).
  External figures include setup/final I/O, and CPU-only/off have one control
  each; do not treat these noisy whole-invocation estimates as precise pure
  steady-state timer costs. Rank-zero printed timestep means are supplemental
  only, explicitly labelled in JSON rather than substituted for rank maxima.
- Measured PDF CSV size at1000 steps/every100:1,192,157bytes for10 samples,
  or ~0.60MB for500 steps/every100 (five samples, run-dependent integer lengths).
  Dense200-step file23,841,452bytes. No extra full-field snapshots are needed.
- Reproduction and results retained locally in
  `runs/jupiter-velocity-pdf-20261116`: `validation-summary.json`,
  `production-summary.json`, `smoke-summary.json`, `overhead.csv`,
  `source-provenance.json`, and extracted `artifacts/` from the CRC-read and
  path-validated224-member `validation-artifacts.tar.gz`. Includes original
  executed driver, build/job/module/rank scripts, every config/solver log,
  raw PDF/flow/budget/timing CSVs, source archive and hashes, exact comparison
  assertions, hardware/topology and allocations. Full generated checkpoint/
  snapshot/probe comparisons were performed remotely; large fields were not
  downloaded and ground truth was not changed. `job-accounting.txt` separately
  records smoke166s, first-attempt93s, continuation614s at288 billed CPUs:
  total69.84 core-hours including the failed assertion attempt.
- Final working source differs from the tested source archive only in explanatory
  comments/whitespace in run.conf, F.c and velocityPdf.cu; executable-token
  equality checked and both hashes recorded. The repository validation driver
  additionally checks reuse fingerprints; the exact executed driver is retained
  in artifacts. No solver logic changed after the passing tests.
  Commit and push authorized by Jannis on2026-11-17.
- Remaining limitations: fixed bounds/bins (tail counters expose future clipping),
  no in-solver time average or guarantee of statistically independent samples,
  finite phase-shifted lattice rather than fixed-grid dephasing, synchronous
  root CSV output, legacy startup/historical budget discrepancies recorded above,
  and overhead measured for512^3/four GH200s only. No V100/laptop/16k-grid
  performance extrapolation is presented as measured validation.
- Related sampling study: the longer full-grid snapshot/probe comparisons,
  bin-resolution and sampling-cadence assessment are in the
  [PDF sampling study](jannis_test_runs.md#velocity-pdf-sampling-study-20261116).
  That study is design evidence, not a replacement for this implementation's
  N32/N512 solver validation or a measured GPU histogram speedup.

## Select timestep-varying or repeated phase shifts (2026-11-19)

- Commit subject: `Add restart-reproducible varying phase shifts`.
  Commit and push authorized by Jannis on2026-11-19 after reviewing validation.
- Request: implement timestep-varying shifts, retain identical repeated shifts
  through a runtime config flag, test on JUPITER using AGENTS.md, document here.
- `application.phase_shift.random=true` uses Philox4x32-10 with the absolute
  step and component in a separate `0x50485331` counter domain; seed defaults
  to2000. `false` repeats libc rand draws and seed1000 reproduces legacy behavior.
  Absent group defaults to repeated1000 for older configs; supplied run.conf
  explicitly enables varying mode. Strict Boolean/seed type/range validation;
  uint64 decimal strings and startup-resolved RANDOM keys are supported.
- RK2/RK3 pass absolute counter, preserving the existing substep shifts. Varying
  generation uses host arithmetic and no new per-step MPI/CUDA synchronization.
  Existing timing-disabled guards remain intact; generation stays inside the
  existing forcing/dealias host timing region, with no new GPU work.
- Checkpoints carry a separate four-uint64 phase metadata dataset. The existing
  forcing schema remains unchanged. Value snapshots carry phase controls to all
  asynchronous CPU writers, including four-writer collective HDF5 output.
  Matching RANDOM restarts recover saved keys; legacy/mode/key/selector changes
  warn, reset sampled histories and require fresh experiment output paths.
  Parent time/step and velocity are retained; malformed metadata aborts.
- Existing user-owned tests/phase_shift_test.py and PHASE_SHIFT_TEST.md were read
  but not changed or adopted as our implementation. Added portable core and
  solver integration tests instead; repeated mode compares against pre-change
  native binaries, while varying mode checks replay and continuous/split state.
- Validation status at2026-11-19 10:40 CET: **GPU numerical validation pending**.
  Current N32 source compiles in CPU-only timing, CPU+GPU-event timing, and
  timing-disabled builds. Production host core test passes its Philox known-answer,
  replay, range, component distribution and high-step/high-seed-bit assertions.
  No N512 build/run was started: passing N32 numerical smoke is still required.
- JUPITER account training2659, partition booster, one exclusive node, four GH200
  compute ranks plus four Grace CPU writers pinned to their GPU-local NUMA nodes.
  Modules: Stages/2025 GCC13.3 OpenMPI5.0.5 CUDA12 HDF5 1.14.5 CMake,
  SciPy-bundle2024.05 h5py3.12.1; CMake Release/CUDA architecture90,
  HIT_BUILD_STATISTICS_TESTS=ON. Each timing build derives its compile controls
  from the recorded build-config-32-{on,gpu,off}.conf, NSS32/RES2.
- Remote root `/e/scratch/training2659/weckesser1/hit-phase-shifts-20261119`;
  local evidence `runs/jupiter-phase-shifts-20261119`. Reproduce builds with
  `bash -l build.sh 32`; host check `build32-on/phase_shift_core_test`.
  Submit `sbatch job.sh smoke`. The corrected driver rebuilds N32, runs all smoke
  checks and independent Python phase references, and only after the passing
  smoke marker builds N512 and runs production validation in the same allocation.
  This prepared chain is not described as a completed test.
- Job3001063 was initially requeued after node initialization failure; when it
  eventually ran, the driver failed before solver execution on a leftover,
  unbuilt PDF-fixture invocation. Removed that invocation; retained failed logs.
  Job3001253 reached a compute node, but its launcher then failed on the Slurm
  allocation-provenance RPC with `Socket timed out on send/recv operation` before
  running any solver cases. Corrected launcher now bounds that query to15s and
  falls back to explicit SLURM job/node/task environment and hostname. Retrying
  submission failed with `Batch job submission failed: Connection reset by peer`.
  SSH/filesystem access works; scheduler queries and submission are the blocker.
- Prepared numerical assertions: native pre-change repeated mode, absent group,
  custom repeated key, both forcing methods; varying replay and split25+25 versus
  continuous50 state/probes/scalars/budget/shell/directional/PDF outputs; RANDOM
  key recovery; timing variants; exact one/four-rank phase-sequence agreement;
  invalid config/schema checks, legacy/change warnings, independent Python
  integer-Philox phase values at saved absolute steps and phase-aware SciPy FFT
  PDF checks. These solver assertions have **not yet executed**.
- N512 regression source is the read-only `gound_truth/run-55580608`, using only
  first50 timesteps. SHA256 of local output CSVs and their previously copied
  JUPITER `hit-correlation-20261113/ground-truth` counterparts match exactly;
  hashes retained in ground-truth-hashes.json. Existing historical JUPITER budget
  discrepancies must be reported alongside native comparisons, not hidden by
  loosening tolerances. Varying shifts intentionally change the trajectory and
  cannot be required to equal repeated-shift ground truth.
- An extra pre-existing standalone forcing-core test failed its exact
  `dt amplitude scaling` assertion. Recompiled untouched pre-feature source under
  the same toolchain and reproduced that failure; retained old-forcing-core-test.log.
  No forcing-core logic/tolerance was modified. This supplementary failure is
  separate from the passing new phase-core test and pending solver validation.
- No performance or anisotropy-removal claim is made. RK2 call sites compile but
  the prepared solver suite exercises production RK3. At that stage no commit/push had been performed;
  user-owned untracked files, run.conf.dat and phase_shift_test.py/its documentation
  were preserved. The required N32 and N512 numerical stages must pass before
  claiming correctness/completion or readiness to commit.
- Access follow-up around10:48 CET: SSH login, training2659 group membership,
  scratch reads, Slurm controller ping and an authenticated `sbatch --test-only`
  submission all succeeded. No account-access revocation was observed. Slurm
  still showed3001253 RUNNING although its log had stopped before solver work;
  cancelled that stale allocation and submitted timeout-safe retry3001436.
  Its initial state is PENDING(Priority); GPU validation remains pending.
- Final follow-up: corrected retry **job3001436 COMPLETED0 in12m05s** on
  jpbo-001-13, four GH200 compute ranks/four local Grace writers. N32 smoke
  completed before any N512 build; all three N512 timing variants then compiled
  and the first50-step production suite completed. Both smoke-passed.txt and
  production-passed.txt contain PASSED. Earlier pending/blocker paragraphs are
  retained as dated test history, superseded by this completed result.
- N32:26 successful solver cases plus expected invalid-configuration/schema
  failures;28 recorded checks. N512:22 successful cases/19 recorded checks.
  Both forcing methods preserve pre-change native repeated-mode state, probes
  and scalar/budget output exactly; absent controls equal explicit repeated1000.
  Full checkpoint datasets match for varying replay and split25+25 versus
  continuous50; snapshots also match in native/replay comparisons, including
  the additive phase metadata when present on both sides. Existing compared
  snapshot/checkpoint/probe HDF5 datasets are exact; the
  added phase dataset is intentionally absent in pre-feature binaries.
- Both modes pass exact split restart checks. RANDOM resumes with the saved
  uint64 key and reaches the numeric-key reference state. One/four-GPU saved
  phase sequences are exact at N32/N512; this assertion does not claim exact
  cross-decomposition FFT state. Changed/legacy controls warn as new experiments;
  invalid Boolean/seed controls and malformed phase dimensions/type/version
  reject. Legacy files are explicitly warned, not labelled exact continuation.
- Independent integer-Python Philox reference reproduces every saved varying
  phase for every tested absolute step/key exactly, including RANDOM and
  one-GPU cases (16 smoke /14 production varying trajectories; result JSON also
  records the exact PDF postcheck). PDF CSV counts/densities are exact for
  replay, continuous versus concatenated split runs, timing variants, numeric
  versus restored RANDOM keys and native repeated-mode comparisons. The extra
  PDF postcheck was rerun successfully for N32 after adding it; no solver logic
  or numerical tolerance changed after the smoke passed.
- Native maximum CSV differences across replay/restart/timing comparisons:
  flow/budget0; shell energy8.67362e-19; directional correlation8.88178e-16;
  directional spectrum6.66134e-16. Existing tolerances remain shell
  rtol1e-12/atol1e-14 and directional rtol2e-11/atol2e-12; exact scalar/budget
  comparisons retain zero tolerance. PDF value comparisons retain exact
  equality. All timing-disabled/CPU-timed/GPU-event-timed trajectories pass.
- Historical gound_truth/run-55580608 first50 regression: scalar columns and
  spectra meet unchanged rtol1e-12/atol1e-14. Largest scalar absolute difference
  is1.56319e-13 in Taylor Reynolds number; largest shell difference8.67362e-19.
  Probe velocity/time/dt/step/phase_shift are exact; positions max1.11022e-16
  (existing coordinate tolerance2e-15). Historical budget derivative/residual
  retains the previously accepted JUPITER/V100 difference2.78533e-12, outside the
  strict historical tolerance. It is **not** a byte-for-byte/strict historical
  budget pass; the native pre-change budget comparison is exact, proving no
  extra legacy-mode budget difference from this change. No tolerance was relaxed.
- Independent double SciPy inverse FFT of saved512^3 fields with the actual
  varying shift validates physical PDF sampling: negative-damping maximum count
  differences u/v/w10/9/10, maximum CDF error8.19564e-8; Alvelius10/7/10,
  maximum CDF error6.70552e-8. All count differences fit the existing near-edge
  classification allowance with velocity tolerance2e-6*max(1,max_abs_velocity),
  actual range1.44518e-5..1.51616e-5. N32 independent counts are exact for all
  components/both forcing methods. This double-vs-float reference allowance is
  not applied to native/restart/replay PDF equality, which remains exact.
- Complete logs/configs/compiler flags/module/rank scripts, validation JSON,
  independent phase/PDF references and job accounting are retained in
  runs/jupiter-phase-shifts-20261119 and matching JUPITER scratch folder.
  All generated raw probe/statistics/timing outputs are retained in the exported
  artifact archive; large checkpoint/snapshot comparisons were executed remotely
  and those fields are excluded from the downloaded evidence bundle. Final
  source hashes identify the tested executable sources; no solver changes were
  made after the passing tests. Commit and push authorized by Jannis after reviewing these results.
- Remaining limitations: no long statistically converged comparison of component
  anisotropy, no measured performance-overhead claim, no separate RK2 numerical
  run, and the unrelated pre-existing host forcing-core exact-scaling assertion
  still fails as noted above. These results validate phase generation, preserved
  repeated mode and restart/output consistency, not removal of the u deficit.
- Export integrity: validation-artifacts.tar.gz was fully CRC-read and all member
  paths checked locally; no full checkpoint/snapshot/field payloads were included.
  The ten changed solver/header/CMake source hashes on JUPITER match the final
  local implementation exactly. Artifact/source snapshots and all accounting
  records include failed and cancelled attempts rather than erasing them.


## 2026-11-30: Crop/reduced-IC preprocessing integration (validation pending)

Working branch `shiva/crop-reduced-symmetry` starts at dev `6c54117`; no commit
or push has been made. Requested order is crop -> dev projected-reduced write
-> optional symmetry of that reduced input. This entry records prepared code,
not completed cluster validation or a performance claim.

- Imported corrected `crop_sergio_ic.cu` and `tools/reflect_ic.py` with their
  dependency file and reflection/cubic CPU tests from shiva_hit `55738e2`.
  Cropper keeps the NS NT inU inV inW outU outV outW command-line interface;
  its input is spectral, no forward FFT is added.
- Added an EXCLUDE_FROM_ALL cropper target to CMakeLists.txt. No solver feature
  switch or numerical kernel was added. Existing default hitMPI build unchanged.
- Added tools/prepare_crop_reduce.py and submit_crop_reduce.sh. A private
  configuration/build reads the full cropped triplet with direct Hermitian
  repair, time=0/max_steps=0, forcing disabled and diagnostics disabled. Existing
  full checkpoint and reduced final writers retain a full initialized reference
  and reduced input, compared before success. HIT_ENERGY_IN and explicit RES
  remain recorded physical choices; their viscosity effect is documented.
- Added tools/reduced_ic.py and submit_symmetry_reduced.sh. Reconstruct full U
  using v/w/u_kx0, perform optional coordinate/cubic vector projection and optional
  common energy scaling, then validate the reduced reconstruction and HDF5 reload.
  Fresh outputs carry zero clock and their own IC metadata, not copied forcing
  history. Input/output overwrite is refused; successful HDF5 publication uses
  an exclusive hard link from a completed same-directory temporary file.
- Config, full reference, crop, logs, source revision/diff, binary/tool hashes
  and validation are retained under the repository results/initial-conditions.
  Separate CPU symmetry job leaves the unmodified reduced input available.
  scripts/ic_environment.sh supplies configurable Lichtenberg module setup.
- docs/INITIAL_CONDITION_WORKFLOW.md documents cluster commands, schema,
  read.file versus restart.from, optional normalization and validation order.
- Local validation on Windows/Python3.12, NumPy2.1.3, h5py3.16.0: 4 new N32
  synthetic CPU tests passed (all seven plane subsets and cubic, both scaling
  modes, full/reduced comparison, retained kx=0 plane, saved-file reload,
  rejection/no-overwrite and separate zero-step configuration). Transferred
  test_reflect_ic.py:4 tests; test_cubic_symmetry.py:12 tests including inherited
  reflection tests. All 20 test invocations passed. Commands:
  `python -m unittest discover -s tests -p test_reduced_ic.py`, and the same
  command with test_reflect_ic.py/test_cubic_symmetry.py. Git Bash `bash -n`
  passed for both launchers and scripts/ic_environment.sh; Python syntax and
  git diff --check passed.
- CPU validation thresholds are explicitly approximate: relative reconstructed
  field L2 and energy 1e-6, Hermitian/divergence 1e-5, reflection residual 1e-6,
  zero Nyquist planes. GPU float/FMA reconstruction must still be compared.
- Remaining required validation: CUDA crop compile/execution, actual zero-step
  dev conversion and GPU reload at N32; then N512 first50-step regression with
  matched baseline settings, plus intended changed-IC comparisons. Full/reduced
  storage is not claimed bitwise equivalent. No CUDA/MPI toolchain or cluster
  execution is available in this local environment, so those stages and
  performance measurements are pending. No ground-truth files were changed.
- src/*, production run.conf, forcing, PDF sampling, MPI communication, runtime
  reflection monitoring and RK algorithms were not changed. Runtime symmetry
  monitoring remains a separate future integration, not enabled by these tools.


## 2026-11-30 ? Add isolated MATLAB initial-condition comparison

Commit subject (not committed): Add MATLAB comparison for cropped and reduced initial fields.

- Added `tools/matlab/iccheck/` with the existing local Sergio/cropped comparison,
  cache, PDF and spectral helpers. Original `P:/code/iccheck` files are unchanged.
- `run_iccheck.m` exposes input paths, optional reduced cases and output/cache
  settings. No SST simulation history, T_ref, averaging or solver execution is
  included. This addition does not edit solver sources, run.conf or build logic.
- Added native v/w/u_kx0 reduced reader, preserving kx=0 and reconstructing U
  otherwise. It rejects nonzero time/n_file and invalid schemas. A shared
  half-spectrum expansion checks Hermitian endpoints before inverse FFT.
- Original-to-raw-crop checks remain separate from initialized reduced and
  optional symmetric reduced cases. Added target-stage spectral_checks.csv.
- Coordinate reflection CSV residuals now use the runtime factor-two norm
  convention (old standalone MATLAB helper omitted that factor). Diagonal/cubic
  residual validation remains in Python; MATLAB does not claim a full cubic test.
- Source paths are configured rather than hardcoded to this user's initial files.
  Cache signatures include new reader helpers; original data are not overwritten.

Validation performed locally with MATLAB R2024a, software OpenGL, and Python
NumPy/h5py C-order synthetic HDF5 fixtures (16 cubed source, 8 cubed target):

```text
python tests/make_matlab_ic_fixture.py <temporary-fixture-directory>
matlab -batch "addpath('tools/matlab/iccheck'); test_iccheck('<temporary-fixture-directory>');"
```

The final integration test passed: all three retained-mode relative errors were
zero; source/crop divergence was 1.385636053344e-08; low-pass/crop correlations
were one. Reduced reconstruction and energy checks passed at 1e-6 tolerance;
Parseval, x-reflection, all five case plots, cache reuse, saved diagnostic tables
and rejection of non-initial reduced timestamps passed. A generated U/V/W PDF
figure was visually inspected. Initial test failures from imported encoding,
a synthetic fixture list alias and omitted low-pass spectral storage were fixed
before the successful full rerun. No performance claim is made.

Actual 512/1024-grid MATLAB memory/performance and cluster CUDA/MPI preprocessing
validation remain pending. The full-spectrum plotting approach can use substantial
RAM. This standalone MATLAB test does not substitute for the previously required
N32 solver smoke test followed by N512 regression. Changes remain uncommitted.


## 2026-11-30 ? Extend initial-condition preprocessing to spectral resizing

Commit subject (not committed): Support spectral upsampling with fixed-viscosity configuration.

- Extended prepare_crop_reduce.py to accept even smaller/equal/larger grids.
  `auto` uses reference NSS/RES (explicit flags or HIT_REFERENCE_NSS/RES) and
  unchanged energy_in to compute target RES. Numeric RES remains explicit target
  RES for compatibility. Manifest records nominal viscosity and code Reynolds.
- Existing submit_crop_reduce.sh now forwards reference options, builds from the
  computed configuration, validates actual HDF5 viscosity (relative 2e-6), and
  optionally invokes reduced symmetry via HIT_SYMMETRY/HIT_NORMALISATION.
  Existing separate symmetry launcher remains supported. Production code unchanged.
- Added spectral_resize.py: sequential x-slab HDF5 processing, Fourier coefficient
  scaling (NT/NS)^3, truncation/zero-padding, exclusive outputs, finite/shape and
  source Nyquist checks. Reopens outputs before writing resize_validation.json;
  validates mapping, target divergence, Hermitian endpoints and zero Nyquist modes.
  It validates BEFORE dev's initialization can filter or project the field.
- Standalone crop_sergio_ic.cu accepts both directions, bounds source mappings,
  and rejects nonfinite coefficients/nonzero source Nyquist for upsampling or
  identity. It still holds whole components in GPU memory; the launcher uses
  the streamed CPU/HDF5 implementation instead. CUDA compilation remains pending.
- MATLAB's existing comparison now builds a resized reference for smaller/equal/
  larger targets, tests all target coefficients including padded bins, retains
  separate initialized/symmetric cases, and reports viscosity-based initial
  scales. No viscosity is guessed from grid size; absent values yield NaN.
  Taylor Reynolds is a measured isotropic-definition diagnostic, not enforced.

Validation: 23 Python tests passed across test_spectral_resize.py (3),
test_reduced_ic.py (4), test_reflect_ic.py (4), test_cubic_symmetry.py (12).
New tests cover 32->16/32/48/64, independent source-to-target mapping, energy
preservation for retained bandlimited fields, nested-grid physical sample
agreement, exact 32->64->32 round trip, constant nominal viscosity, Nyquist
rejection, and reduced symmetry/common-energy rescaling after both directions.
Both Bash launchers pass bash -n. MATLAB R2024a test_iccheck passed on Python
HDF5 fixtures for 16->8, 16->16 and 16->32, including plots, cache, initial-only
input rejection and finite Reynolds/scale tables. Commands are in the workflow
and MATLAB README. Original P:/code/iccheck and solver src/run.conf unchanged.

Remaining validation: no cluster CUDA/MPI smoke test, N512 first-50-step
regression, standalone CUDA cropper build/run or large-grid performance run was
performed. Follow repository N32-before-N512 order; do not treat CPU/MATLAB
success as solver validation. Nonzero unpaired source Nyquist modes are rejected,
not split. Large-grid initialization, symmetry and MATLAB still need full-volume
memory; streamed resizing alone does not make arbitrary target sizes feasible.


## 2026-12-01 ? Select CPU or CUDA initial-condition resizing

Commit subject (not committed): Add selectable CUDA resizing with shared validation.

submit_crop_reduce.sh accepts HIT_RESIZE_BACKEND=cpu|cuda (default cpu), records
its selection, builds crop_sergio_ic only for cuda, and runs that executable
with one srun task. Reduced conversion and optional symmetry remain unchanged.
CUDA output is validated before initialization by the same spectral_resize.py
mapping/physics validator used by CPU output. Added --validate-only; it never
rewrites fields and verifies target schemas. CUDA binary hashes are recorded.

Validation: all four test_spectral_resize tests passed, including up/down/equal
mapping, fixed viscosity, symmetry, validation-only byte preservation, and
corruption rejection without a success report. Bash syntax and git diff --check
passed. No CUDA compiler/device or cluster run was available locally: actual
CUDA execution, N32 backend equivalence and subsequent N512 first-50-step
regression remain pending. No timing improvement is claimed. No source solver,
production run.conf, MATLAB logic or allocation changes were made.


## 2026-12-02 - Document complete cluster resize submission

Commit subject: Document complete cluster resize submission.
Documents backend-selection commit 88961e2.

Added the user's complete CUDA 1024-to-32 submission example with generic
--gres=gpu:2, NVIDIA constraint, two tasks, eight CPUs/task and 8G/CPU,
reference settings, Python environment and absolute Sergio input paths.
Explained resource overrides, single-GPU cropping versus two-rank initialization,
automatic RES, symmetry choices, output locations and pending cluster validation.
Usage instructions remain in docs/INITIAL_CONDITION_WORKFLOW.md; the new root
README was removed at the user's request to avoid duplication. Documentation
only; no launcher, solver, configuration or numerical changes.
Validation: git diff --check; referenced documentation paths checked.


## 2026-12-07 - Parallelize CPU spectral resizing and validation

Proposed commit subject: Add process-parallel CPU spectral resizing.

Added --workers (default 1) to tools/spectral_resize.py. Spawn-based processes
work on independent U/V/W files during input checks, resize and mapping checks;
these stages use at most three workers. Target spectral diagnostics partition
x slabs across workers and combine scalar sums in deterministic partition order.
No shared HDF5 output writer and no full-volume process transfer is used.
The slab memory bound applies per worker. Serial remains the default. Output
coefficients and numerical conventions are unchanged; diagnostic reduction order
can differ at floating-point roundoff. Reports include worker count and stage
wall times (read/map/write includes I/O, not isolated compute time).

submit_crop_reduce.sh accepts HIT_RESIZE_WORKERS and checks it against allocated
CPUs per task; the same setting covers CUDA-output CPU validation. CUDA resizing,
solver src files, production configuration and MATLAB algorithms are unchanged.
The workflow documentation includes a standalone Windows/Python invocation that
requires neither GPU nor Slurm. Reduced solver initialization remains separate.

Validation: five resize tests passed, including serial/parallel coefficient
identity for 32->16/32/48, four-worker diagnostics, invalid-worker and parallel
Nyquist rejection, and corrupted-output rejection. Four reduced-field, four
coordinate-reflection and twelve cubic-symmetry tests also passed. Bash syntax
and git diff --check passed.

Real local input: P:/intialc/owngen/cropped_spectral_N512_55620969, corrected
512^3 unsymmetrized triplet. Separate output root:
P:/intialc/owngen/cpu_parallel_validation_20261207.
Three-worker 512->256 and 512->768 resizes passed, each with zero mapping error
and zero Nyquist amplitude. Energies were 3.290432950048775 and
3.293211554373883; relative divergence 1.4328e-8 and 1.8159e-8; Hermitian
endpoint L2 residuals 6.7215e-8 and 7.0433e-8. Initial total wall times were
4.73 s and 30.53 s, including validation. These are individual timings on
network storage, not a controlled speedup claim. Reports and tool hashes are
saved with the outputs. Full spectral triplets were generated, not new reduced
solver checkpoints; no initial symmetry was applied.

MATLAB validation results and serial comparison are recorded below. Cluster CUDA/MPI N32 smoke and N512 solver regression remain pending;
these local preprocessing checks do not substitute for solver validation.

Real-field serial reference runs additionally compared every stored coefficient
against the parallel 256^3 and 768^3 triplets: bitwise identical for all U/V/W.
Serial totals were 7.05 s and 65.29 s versus the earlier parallel 4.73 s and
30.53 s. Network caching, run ordering and concurrent MATLAB work prevent
interpreting these single runs as a controlled speedup benchmark. The complete
per-stage times are in serial_parallel_comparison.json in the output root.

MATLAB R2024a completed both real-field cases with 20 PNG figures each (40 total),
including radial/common-range/cumulative spectra, premultiplied spectra, PDFs,
component variances, kinetic energy, directional spectra and isotropy ratios.
Both passed Fourier comparison, physical correlation, spectral divergence,
Hermitian/Nyquist and Parseval assertions. Upsampling physical energy changed
by approximately -0.000002 percent; maximum component Fourier relative L2
error was 2.90e-8. Post-run CSV checks confirmed unit PDF areas and agreement
of all directional spectra with the independent resized reference. Figures
were inspected; downsample cutoff-end isotropy spikes should not be interpreted
as physical anisotropy. The original source is the corrected 512^3 field, not
the original 1024^3 triplet. No new symmetry was applied.
Reproduce MATLAB checks with run_local_checks.m in the output root; completion
is recorded in matlab_validation.log and graph_audit.json. Existing MATLAB
algorithms were used unchanged. These checks do not prove statistical isotropy.

### 2026-12-07 — Add reusable local resize and prepared-case plotting launchers

Commit subject: `Add daily initial-condition resize and plotting launchers`.

- `scripts/resize_ic_local.ps1` accepts source/target resolution, explicit U/V/W
  inputs, new output directory, CPU worker count, CPU/CUDA backend and executable
  paths. It validates the full triplet before plotting; failed commands stop the
  workflow. Existing output directories are rejected. This local wrapper does
  not perform dev GPU initialization or symmetry projection.
- `tools/matlab/iccheck/run_prepared_ic.m` reads the resize report rather than
  requiring repeated edits to a MATLAB script. It discovers optional reduced and
  symmetric stages, retains caches, and calls the existing initial-condition
  comparison/diagnostics without changing their numerical definitions. Source
  overrides and platform-independent target basenames support cluster-to-Windows
  transfers. Source files must be colocated.
- `submit_ic_plots.sh` launches only MATLAB analysis in a CPU Slurm allocation.
  It inherits site modules and accepts HIT_MATLAB. It does not rerun resizing or
  request a GPU. Daily commands and fetch instructions are in the workflow doc.
- Validation: PowerShell CPU parallel 32-to-16 resize plus MATLAB R2024a plotting
  completed successfully; retained-mode error zero. Serial 32-to-48 resizing
  passed with mapping error zero; MATLAB retained-mode errors below 2.6e-8.
  The latter used Linux paths in a relocated test report and explicit Windows
  source overrides. Existing-output rejection passed. Bash syntax checks passed
  for both Slurm scripts. No production solver source/configuration was changed.
- Cluster Slurm/MATLAB licensing and Windows CUDA execution are not tested here.
  Earlier CUDA/MPI N32 and production N512 regression requirements remain pending;
  these local preprocessing checks do not replace them.

### 2026-12-07 — Add CPU-only projected reduced initial conditions

Published to the feature branch at the user's explicit request for cluster testing; GPU validation remains pending.

- Added `tools/cpu_project_ic.py`: fresh initialization from resized spectral
  triplets using the rounded-shell support of `src/dealias.cu`, zero-mode removal,
  solenoidal projection and Hermitian boundary repair. No FFT, forcing or RK
  changes. Projection runs in shared-array NumPy threads over disjoint x slabs;
  file writes and final metrics remain serial. Full spectra are held in memory.
- Writes `initialized_full.h5` and dev-schema `initial.projected-reduced.h5`
  (v, w, u_kx0, nu, time=0, n_file=0), then independently reopens and reconstructs
  for validation. Exclusive outputs and final success metadata prevent silent
  overwrite or mistaking partial files for completed cases. Retains the full
  projected reference; does not introduce symmetry or energy normalization.
- Local PowerShell launcher now runs CPU reduction before MATLAB by default;
  `-SkipReduction` preserves the old resize-only workflow. `-Nu` defaults to
  0.001 for this case and must be set appropriately for other cases. No runtime
  RES or production configuration changes are made. MATLAB already discovers
  the optional reduced stage through `run_prepared_ic`.
- Three independent small-grid CPU tests cover analytical Helmholtz projection,
  serial/threaded equality, mean removal, rounded-shell cutoff, reconstruction,
  schema/clock/nu, overwrite protection and invalid arguments. All passed.
  Existing four reduced-format/symmetry tests also passed. PowerShell 32-to-16
  workflow completed including MATLAB plots and discovery of the reduced stage.
- Real corrected N512 input: K 3.293211573935 -> 3.293013010577;
  divergence 1.44339e-8, Hermitian residual 0, reconstruction relative L2
  3.69524e-8. CPU conversion/validation took 62.34 s on the local machine with
  three projection threads; not a controlled parallel speedup benchmark.
- Required N32 GPU reload/smoke test and N512 first-50-step comparison against
  gound_truth remain pending because no local CUDA/MPI solver execution is
  available. CPU formula agreement is not a claim of bitwise CUDA equivalence.
- Additional real local cases: down256 reconstruction error 3.61446e-8,
  divergence 1.43615e-8, K after initialization 3.286382380437;
  up768 reconstruction error 4.09937e-8, divergence 1.49741e-8,
  K after initialization 3.293210865082. Both Hermitian residuals are zero.
  Outputs were added to cpu_parallel_validation_20261207/down256 and up768;
  the standalone N512 output is cpu_reduced_validation_20261207/N512.
  Original resized triplets were retained unchanged.
- MATLAB completed for both down256 and up768 including the reduced stage.
  The independent CSV audit checks reduced-stage energy/Parseval, PDF unit areas
  and directional spectrum integrals against variances. See local
  cpu_reduced_validation_20261207/matlab_audit.json. These are preprocessing
  checks, not the pending solver trajectory regression.

### 2026-12-07 � Expose CPU reduced initialization in Slurm launchers

Commit subject: `Add CPU-only Slurm initial-condition workflow`.

- Added `submit_crop_reduce_cpu.sh` with a CPU-only allocation and shared-pipeline
  invocation. The shared launcher accepts HIT_REDUCTION_BACKEND=cpu|gpu (default
  gpu), independently of the resize backend. CPU-only runs skip CUDA/MPI setup,
  CMake and solver execution, taking nu from the prepared reference configuration.
  Optional symmetry and validation retain the existing output layout and commands.
- Build only the targets needed by selected stages; record reduction selection
  and CPU conversion tool hash. Add explicit missing-tool and failed-command
  diagnostics to avoid empty error logs from silent command-v checks.
- Bash syntax checks passed for both launchers. Actual local Bash execution with
  a synthetic N32 triplet, 3 workers, CPU resize/reduction, x symmetry and common
  normalization completed; reconstruction, viscosity and symmetry validation
  reports were produced. This used simulated Slurm environment variables, not a
  scheduler allocation. Seven CPU/reduced unit tests also passed.
- Published at the user's request to enable cluster testing. Actual Slurm jobs,
  CUDA/MPI reload and N512 trajectory regression remain pending. Solver sources
  and production run.conf are unchanged.


## Publish named reduced initial conditions beside case folders

Commit subject: `Publish prepared initial conditions and select configuration`.

- Added tools/publish_prepared_ic.py: publish validated reduced inputs directly in
  initial-conditions with grid/symmetry/normalisation/case names, exclusive creation,
  hard-link/copy fallback, JSON sidecar, and a publication lock. Keep all existing
  case-local data for MATLAB; users can later delete bulky case data independently.
- Cluster resize and standalone symmetry cases now live beneath initial-conditions.
  Local output directory defaults there; explicit paths remain supported. Local
  symmetry selection calls the existing reduced symmetry tool.
- After preparation succeeds, back up and narrowly patch repository run.conf:
  NSS, RES, energy_in, read.file and restart.from. Preserve other settings; clear
  restart.from because these are fresh ICs. Derive local RES from explicit nu;
  cluster uses the validated preparation manifest. Add explicit opt-outs.
- MATLAB already locates case-local data and writes figures within the case, so
  its code did not need modification. Solver sources and numerical/file-format
  algorithms are unchanged. Existing real run.conf/data are not edited now.
- Validation: four tiny synthetic publication/configuration tests passed, including
  symmetry naming/mismatch, backup and preserved settings, collision refusal,
  viscosity-to-RES conversion and unsupported-config refusal. PowerShell and both changed Bash launcher syntax
  checks passed; git diff --check passed. No real resizing, MATLAB plots, or solver run requested
  or performed. Existing CPU-versus-GPU numerical regression remains pending.


## Add independent headless Python initial-condition plots

Commit subject: `Add headless Python initial-condition analysis`.

- Added tools/plot_initial_conditions.py, tools/requirements_ic_plots.txt and
  submit_ic_plots_python.sh. Matplotlib Agg avoids the cluster MATLAB/Qt display
  failure. One CPU process reads spectral components sequentially; threaded SciPy
  inverse FFTs create physical PDFs. No input, run.conf, MATLAB or solver changes.
- Reproduce the original/common/cumulative/PDF/slice comparisons and the extended
  energy/variance/radial/premultiplied/directional/isotropy figures for all available
  initial-condition stages. Reduced U reconstruction, R2C weights, N^-6 energy
  scaling and half-folded directional normalization follow the MATLAB reference.
- Use separate initial_condition_analysis_python outputs and fingerprinted small
  NPZ caches. Preserve MATLAB caches. Save explicit success manifest, CSV numeric
  tables and a graphics smoke image. Fresh-IC checks reject nonzero restart clocks.
- Documented histogram bin-placement differences, conservative rebinning,
  snapshot-only interpretation, reflection/viscosity conventions and memory costs.
  PDF area is one; component PDFs are not silently RMS standardized.
- Validation: three unittest methods passed, including independent full-FFT N32
  checks (nonzero Nyquist), analytic up/identity mapping, cache roundtrip and 26
  exported images. A separate synthetic 64->32 N32-target run exported 26 figures.
  Local MATLAB R2024a makePlots=false comparison: variance max absolute difference
  2.8e-16, directional max 3.9e-16, total kinetic energy max 9.98e-9; physical
  scales passed rtol=2e-6. Histogram bins differ, so pointwise PDF equality is not
  claimed. PDF/spectrum images inspected visually. Bash syntax check passed.
- Tests used isolated temporary fixtures, not production 1024 fields. Cluster
  plotting and large-field resource measurements remain pending. No CUDA/MPI
  integration, initial-field rewriting, forcing or time integration was performed.

## Add tiled MPI preparation with direct reduced output (cluster-test branch)

- Added `tools/spectral_tiles.py`, `tools/mpi_prepare_ic.py`,
  `tools/mpi_reduced_pdf.py`, two corresponding MPI Slurm launchers, dependency
  list and numerical/MPI regression tests. Existing solver sources, GPU paths,
  run.conf, cropping scripts, MATLAB and previous plotting programs are unchanged.
- Preparation uses bounded spectral tiles, projection, Hermitian repair, optional
  coordinate/cubic symmetry and common rescaling; writes only the reduced format.
  RES/nu are computed from explicit reference parameters and recorded, but this
  new tool deliberately does not rewrite production configuration.
- mpi4py provides MPI operations; source partners are read on demand. A rank-zero
  serial incremental chunked HDF5 writer avoids a parallel-h5py requirement and
  skips unwritten zero chunks. This is not a collective MPI-IO implementation.
  Single-writer throughput and redundant symmetry I/O remain limitations.
- PDF analysis reconstructs one component at a time in memory using a distributed
  inverse FFT with one Alltoall per component. It writes histograms/images only.
  Dense per-rank memory and 32-bit MPI count restrictions are checked before FFT.
- Local environment: Windows Microsoft MPI 10.1.12498.52, mpi4py 4.1.2,
  Python 3.14.6, NumPy 2.5.5, serial h5py/HDF5 2.0.0. No CUDA compiler flags,
  GPU placement or solver executable are involved in these preprocessing tests.
- `test_mpi_prepare_ic.py`: tiled results agree with the existing resize/project/
  symmetry pipeline for N32 input to N16/N32/N48; all seven coordinate subsets
  and cubic symmetry tested (relative tolerance 3e-7). Direct output, independent
  inverse FFT, overwrite rejection, sparse N256 output and FFT budget rejection
  are covered. `check_mpi_ic_integration.py --mpiexec <Microsoft MPI launcher>`
  passed preparation with 1/2/4 ranks at N48 after N32 unit smoke tests, and
  full-grid PDFs with 2/4 ranks. Pointwise FFT tolerance rtol=2e-5, atol=1e-6;
  variance tolerance 1e-6. Histogram differences are bounded by samples near
  bin edges because exact symmetry zeros are sensitive to FFT rounding.
- Real source test: Sergio 1024->32, 2 MPI ranks on this single local machine,
  tile=64, no symmetry/rescaling, reference NSS512/RES1.35726, energy_in=1.
  Elapsed preparation 35.12 seconds (one run, not a scaling benchmark).
  Output: P:/intialc/owngen/mpi_reduced_local_validation/N32.projected-reduced.h5.
  Energy=2.924305170060731, nu=0.0009999979922698746, RES=0.08482875,
  relative divergence=1.192564436803303e-8, Hermitian residual=0.
  v, w, u_kx0 and nu are exactly equal to the prior local validated N32 file
  under local_N32_cluster_comparison_20261213/resized_N32_local.
  Three full-grid PDF PNGs/CSVs and completion report saved under PDF_N32.
- Local tests do not establish multi-node scaling or GPU solver compatibility.
  Required solver N32 reload smoke and then production N512 first-50-step
  comparison against gound_truth/run-55580608 remain pending: no cluster/GPU
  execution is available in this local check. Ground truth was not modified.
  Do not treat this implementation as production validated until those
  repository-required stages pass. No extreme-grid DNS claim made.

- Additional checks: existing CPU projection tests (3) and spectral resize tests
  (5) passed. Bash syntax checks passed for both new launchers; new shell files
  use LF without BOM. The generated real-field u PDF was visually inspected.

## Add reduced-file spectral figures and combined MPI IC analysis (cluster-test branch)

- Added `tools/reduced_spectral_diagnostics.py`,
  `tools/mpi_analyze_reduced_ic.py`, `submit_reduced_analysis_mpi.sh` and
  `tests/test_reduced_spectral_diagnostics.py`; documented commands/output layout
  in INITIAL_CONDITION_WORKFLOW.md. Existing preparation, PDF-only workflow,
  MATLAB code, solver sources, run.conf and build flags were not changed.
- Reconstruct U only in bounded spectral tiles. MPI-reduce radial shell spectra,
  all nine directional component spectra, covariance, divergence, spectral curl,
  Hermitian endpoint and coordinate-reflection diagnostics. Match the earlier
  half-folded directional convention and remove only the global mean for
  fluctuation quantities. Spectral analysis performs no FFT and writes no fields.
- Added fifteen spectral/energy/anisotropy images and numerical CSVs, including
  compensated radial and longitudinal spectra, dissipation-range normalization,
  longitudinal validation format with insets, isotropy and five-shell slopes.
  The combined driver also runs full-domain PDFs for each requested reduced IC,
  compares physical/spectral component variances, and writes a final manifest.
  Multiple inputs get separate case folders and a radial-spectrum overlay.
  No original full-triplet comparison or physical slice is inferred from a
  single reduced field. No time history or stationary-state claim is introduced.
- Tests: N32 synthetic finite mean fields compare tiled radial/directional
  spectra, covariance and epsilon with the existing plotting calculations;
  independent physical means, two tile sizes, bad-field rejection, exact power
  law slope and all fifteen PNG outputs pass (3 unittest methods).
- Real Sergio-derived reduced N32 analysis completed on the local Windows
  Microsoft MPI environment with two ranks, tile 11, including three PDFs.
  Four-rank tile-7 spectral-only execution also completed. Across rank/tile
  choices, maximum radial-table difference was 1.55e-15, directional tables
  4.44e-16, covariance 2.22e-16. Comparisons used rtol=1e-10, atol=1e-12.
  Spectrum/PDF variance comparison uses rtol=3e-6, atol=1e-12. Longitudinal and
  directional PNG layouts were inspected; titles/legends are outside data axes.
- Final local artifacts: P:/intialc/owngen/mpi_reduced_local_validation/
  complete_analysis_N32 (case_01/spectra, case_01/pdf, root manifest/overlay).
  Shell syntax check passed; the new Slurm script uses LF without BOM.
- Remaining limits: spectral diagnostics scan the logical grid (bounded memory,
  not bounded work for extreme zero-padding); PDFs require dense distributed
  FFT memory. Domain is explicitly the solver's 2*pi cube. Zero dissipation
  suppresses normalized plots. Scale definitions do not certify isotropy.
  Actual multi-node cluster validation, GPU reload N32 smoke and production
  N512 first-50-step ground-truth regression remain pending as recorded above.
  Published for cluster testing at the user's explicit request; production
  validation remains pending. gound_truth was not modified.

## Make MPI IC launch site configurable

- The three MPI IC Slurm scripts now source optional HIT_MODULE_SETUP inside each
  job and share scripts/mpi_ic_runtime.sh. The default launcher is mpiexec
  within the Slurm allocation. HIT_MPI_LAUNCHER=srun remains available where
  site MPI has working Slurm PMI/PMIx integration. No site module path is
  embedded in these MPI launchers.
- This follows the cluster smoke test where interactive OpenMPI 4.1.8 could
  import mpi4py, but direct srun reported missing PMI support. A second
  interactive test resolved /usr/bin/mpiexec after salloc opened a shell with
  no modules. The user subsequently loaded the matching OpenMPI module inside
  that shell. A successful two-node mpiexec reduction and batch run remain
  pending.
- Bash syntax checks passed for all three launch scripts and the shared helper.

- Fixed batch-spool path resolution. Slurm runs a copied script under its spool
  directory, so helper loading now uses the resolved HIT_REPO or SLURM_SUBMIT_DIR
  path. Job 58613443 failed before Python at the old helper path.

- Job 58613648 exposed a preflight mpi4py import outside mpiexec in the
  preparation batch script. Removed that direct MPI initialization. MPI is
  now initialized by the launched workers only. Cluster rerun remains pending.

## Auto-select validated MPI initial conditions

- `submit_prepare_ic_mpi.sh` now calls `tools/select_mpi_ic.py` after MPI preparation succeeds. The selector checks the validated sidecar, HDF5 metadata/layout and viscosity scaling, then backs up and atomically updates only the fresh-IC fields in `run.conf`. `HIT_UPDATE_RUN_CONF=false` opts out; the Python preparation tool alone leaves the configuration untouched. No full U/V/W intermediate files are added.
- The change avoids manually copying NSS/RES and the reduced-file path into the solver configuration. RES scales with NSS to keep nominal viscosity fixed at constant `energy_in`; it does not guarantee unchanged measured turbulent Reynolds number after cropping.
- Local validation: Python syntax compilation and shell syntax check. The focused HDF5 test is included but could not run in this Windows shell because h5py is unavailable. The observed cluster MPI preparation and analysis jobs 58613824 and 58614141 completed before this configuration change. Cluster test of the new auto-selection and GPU reload N32 / production N512 first-50-step regression remain pending.

## Accept interleaved MPI analysis inputs and options

- `tools/mpi_analyze_reduced_ic.py` now uses argparse interleaved parsing so the Slurm launcher can place its default options between the first and later reduced-file paths. This fixes two-case spectrum overlays; a one-case job is unchanged.
- Job 58658660 failed with exit 2 before creating a comparison image because the second positional path followed `--output` and other options. A focused parser regression covers two inputs and `--spectra-only`; cluster rerun remains pending. No solver code or prepared IC data changed.

## Reproduce legacy initial-condition comparisons with MPI

- Added `tools/mpi_compare_initial_conditions.py` and `submit_compare_initial_ic_mpi.sh`. Component inverse FFT/PDF work is spread across MPI ranks; one rank performs vector checks. Rank zero gathers compact diagnostics and reuses the established Python initial-condition plotting formulas. The raw crop is computed from the source spectral mapping and never saved as full U/V/W files.
- This addresses the missing original-versus-cropped cutoff and low-pass comparison figures in single-input reduced-field analysis. It is intentionally limited to initial snapshots; SST time histories still require simulation statistics.
- Python syntax compilation passed locally. A synthetic numerical/figure test is included, but local scientific dependencies are unavailable; the 1024-to-32 cluster comparison and memory use remain unvalidated. No solver code or prepared field was changed.
