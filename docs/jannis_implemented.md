# Jannis implementation and validation record

## Establish the current dev timing baseline (2026-11-02)

### Scope and source

- Request: test the code as it is, in AGENTS.md order, and retain a timing
  baseline for future performance work. No solver source was changed.
- Source: `dev`, commit `cc95995149a79ab39c85e0f278c31b0969149460`.
- Jannis's records belong in this file. AGENTS.md now explicitly directs
  Jannis's work here and leaves `docs/paul_implemented.md` for Paul's work.
- Stored ground truth was read only; Git LFS assets were hydrated from their
  existing objects. No ground-truth values were regenerated or overwritten.

### Reproducible setup

- Evidence directory: `runs/dev-timing-baseline-20261102/` (ignored by Git).
- Cluster directory: `/work/scratch/jw75jula/hit-dev-baseline-20261102`.
- One node `gvqc0003`, two Tesla V100 GPUs, one compute rank per GPU, six
  CPUs/rank, 3800 MiB/CPU, `HIT_IO_RANKS=0`, `OMP_NUM_THREADS=1`.
- Modules: `gcc/11.5.0-z7mc`, `cuda/12.9.1-rccb`, `openmpi/4.1.8-6xzv`,
  `openmpi/4.1.8-6xzvfyp/hdf5/1.14.6-kega`.
- CMake Release, CUDA architecture 70. Timing/NVTX definitions are derived from
  each saved run.conf. Full caches, flags, hardware/driver/MPI details,
  allocation, source archive, input/executable hashes and configs are retained
  in the evidence directory and its artifacts archive.
- All variants use host-staged collective FFT exchange, forcing enabled,
  RES=2, CFL=0.5, probes/order 8, scalar/spectrum/budget collection enabled.
- N=512 production settings are preserved except max_steps=50 (the required
  regression interval) and isolated absolute input/output paths. Production
  scalar/spectrum/budget cadence is 5; probes sample every step. The existing
  final full checkpoint and final full field output remain enabled.
- Production uses the configured projected-reduced ISO512 input. A separate
  numerical reference case uses the original U/V/W input and stats_every=1,
  matching the stored ground truth.

### Commands and validation sequence

The retained scripts contain the exact commands and generated configurations:

1. `python3 prepare.py` creates isolated cases from the production run.conf.
2. `bash build.sh` builds N=32 timing-on/off/GPU-event variants using
   `cmake -S . -B build32-MODE -DHIT_CONFIG_FILE=... -DCMAKE_CUDA_ARCHITECTURES=70
   -DHIT_BUILD_STATISTICS_TESTS=ON`, followed by `cmake --build ... -j2 --target hitMPI`.
3. `sbatch smoke.sh`: Slurm job **55853691**, completed successfully in 15 s.
   Each variant ran 20 steps with two GPUs/ranks. Scalar CSVs were byte-identical;
   h5diff passed for probes, full final fields and step-20 checkpoints. Timing
   CSVs existed only in enabled builds. No CUDA/MPI/HDF5/configuration errors.
4. Only after smoke passed, `bash build512.sh` built the three N=512 variants.
5. `sbatch production.sh`: Slurm job **55853723**, seven successful 50-step
   solver invocations on the same allocation: on/off/on/off/on/GPU-events,
   then the original-input ground-truth case. The batch subsequently exited 1
   because its initial postcheck required byte-identical spectrum CSVs.
6. Spectrum differences were quantified rather than hidden: their existing
   atomic floating-point sums are not bitwise deterministic. `sbatch postcheck.sh`
   (job **55853996**, completed successfully in 25 s) required exact scalar/budget
   CSVs and exact probe, full checkpoint and full final-field datasets across
   all production timing variants. Those checks passed.
7. `python runs/dev-timing-baseline-20261102/analyze.py` compares the first 50
   steps against ground truth and creates the retained timing/validation JSON
   and convenient median-repeat timings.csv. Spectrum comparisons use
   rtol=1e-12 and atol=1e-14; other exact-input quantities require exact equality.

### Numerical results

- Original-input reference versus `gound_truth/run-55580608`: all 50 scalar
  rows across 26 columns, all budget samples in the window, and all 50 probe
  samples/coordinates/times/steps/shifts match exactly. The maximum spectrum
  energy discrepancy is **8.673617379884035e-19**, within the stated tolerance.
- All production timing variants give identical scalar/budget CSVs and exact
  probe/checkpoint/final-field datasets. Their spectrum differences are within
  the same strict tolerance. Instrumentation did not change the tested state.
- Production's projected-reduced input is intentionally approximate relative to
  the original input. Representative maximum differences: TKE 1.615e-8,
  dissipation 2.715e-8, probe velocity 1.431e-6, and time 2.038e-10.
- Production accumulated turnovers differ by 3.436e-6 from the every-step
  ground truth because the trapezoid uses a five-step sampling interval. An
  explicitly cadence-matched reference computed in memory reduces that
  discrepancy to 1.822e-10. Stored reference files are unchanged.
- A uniform rtol=atol=1e-6 check does NOT pass every approximate-input output:
  budget dk_dt and residual differences reach 4.765e-6 and 4.788e-6. Finite
  differencing amplifies small input/energy differences. This limitation is
  recorded; no relaxed blanket tolerance or bitwise-equivalence claim is made.
- Ground-truth final fields are from step 5000, so they were not compared to
  step-50 fields. The new step-50 full fields/checkpoints are retained remotely
  and were compared exactly between benchmark variants.

### Performance baseline

The first 10 steps are warm-up. Each primary timing CSV covers **40 RK steps**.
The metric is `rk_step.rank_max_s / calls`: maximum accumulated time across
compute ranks, not rank-zero-local time. Rank 1 is responsible in all repeats.

| Case | RK seconds/step, maximum rank | Whole-process seconds |
|---|---:|---:|
| Timing on, repeat 1 | 1.9009976800 | 104.45 |
| Timing on, repeat 2 | 1.9006310025 | 104.34 |
| Timing on, repeat 3 | 1.9029329425 | 104.62 |
| Timing off, repeat 1 | Not instrumented | 104.51 |
| Timing off, repeat 2 | Not instrumented | 104.38 |
| GPU-event timing | 1.9008371500 | 104.32 |

- Primary median: **1.90099768 s/step**; repeat range **1.90063100ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬ÃƒÂ¢Ã¢â‚¬Å¾Ã‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€šÃ‚Â¦ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦ÃƒÂ¢Ã¢â€šÂ¬Ã…â€œ1.90293294**
  (about 0.12% spread). `timings.csv` is the unchanged full region report from
  median repeat 1; all other original CSVs are retained too.
- Median whole-process timing-on versus off difference is **+0.0048%**. This
  includes startup and checkpoint/final I/O variation and is below observed
  run variation: no measurable instrumentation overhead is resolved here.
- GPU-event RK timing differs by **-0.0084%** from the primary median, also
  within run variation; this is not evidence of a speedup from instrumentation.
- Median primary rk_step total is 76.0399072 s for 40 steps. Inclusive fft_total
  is 72.6774253 s; fft_mpi is 61.1615382 s. These regions overlap and must not
  be summed. Kernel/local FFT/copy regions that are zero with GPU timing off
  are unmeasured, not free; consult gpu-timings.csv for GPU-event measurements.
- The reference is a short, synchronous-checkpoint, two-V100 baseline. It does
  not characterize a 500-step run with periodic checkpoints, scaling, other GPU
  models, or asynchronous writer-rank performance.

### Retained artifacts and future use

- `runs/dev-timing-baseline-20261102/timings.csv`: primary median baseline.
- `gpu-timings.csv`: detailed asynchronous CUDA-event report.
- `timing-repeats.csv`: repeat/overhead measurements.
- `validation-and-timing-summary.json`: all pointwise error metrics and timings.
- `manifest.json`, `artifacts/`, `baseline-artifacts.tar.gz`: source/input hashes,
  hardware, configs, compile flags, process timings, logs and small diagnostics.
- `source.tar.gz`, `prepare.py`, build/job/collection scripts and `analyze.py`:
  exact source and reproducible procedure. Large final fields/checkpoints remain
  on the cluster, outside the small local artifact archive.

For a future change, repeat the N=32 then first-50-step N=512 validation, use
identical hardware placement, compiler flags, input, diagnostics/output cadence,
50-step window and 10-step warm-up. Compare the median maximum-rank RK time
from several repeats; inspect final/checkpoint I/O separately and preserve
correctness comparisons. Small changes comparable to the 0.12% repeat spread
need more measurements. Do not compare this primary CSV to a timing-disabled
or different-cadence/GPU run as if it were the same performance experiment.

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

## Repeat the default-cutoff timing comparison (2026-11-03)

### Scope and controlled setup

- Request: determine whether the configurable-cutoff implementation is slower
  than the preceding code, following the inconclusive single-pair +3.17% result.
- No solver changes or rebuilds. Reuse unchanged dev commit `6b64846` and the
  configurable-cutoff binaries validated on 2026-11-02. Current solver/test files
  match the tested source archive byte-for-byte. The existing successful N=32
  smoke (55862594) and N=512 numerical regression (55862642) remain applicable.
- Job 55881374, local evidence `runs/forcing-cutoff-timing-20261103/`, remote
  `/work/scratch/jw75jula/hit-forcing-cutoff-timing-20261103`.
- One exclusively reserved node gvqc0003; two V100 GPUs used by two compute
  ranks. Same Release flags, architecture 70, MPI/modules and `--bind-to none`.
  CUDA/C++ flags and definitions match old/new for each timing variant.
- N=512, RES=2, CFL=0.5, default k_f=2, projected-reduced input, 50 steps/run,
  ten warm-up steps, all original diagnostics/output cadence and full final
  fields/checkpoints retained. Only output roots differ between repeats.
- Four timing-on pairs, with ordering old/new, new/old, old/new, new/old to
  balance ordering and drift. Then one timing-disabled control per version.
- Primary metric: maximum accumulated RK-region seconds across compute ranks
  divided by 40 measured steps. All four pairs will be retained; report paired
  ratios, spread and an approximate Student-t interval on log ratios (df=3).
- GPU clock/utilization/temperature/power telemetry at five-second cadence;
  input/executable hashes before/after, rank/GPU placement, complete build flags,
  scheduler allocation, exact submitted script and per-case configs/logs saved.
  Full state comparisons occur after all timed runs to avoid concurrent I/O.
- Submitted with `python3 prepare.py; sbatch benchmark.sh`. Initially queued
  because the only usable V100 node was fully allocated. Hardware was not
  substituted to shorten the wait.

### Results

- Job 55881374: COMPLETED, exit 0, 18 min 9 s, start 10:08:17 CET.
  Queue time was about 12 min 15 s; the node became available before Slurm's
  initial estimate. Ten solver invocations completed in one exclusive allocation.
- Slurm reserved the whole node (96 CPUs, 364800 MiB and four V100 GPUs);
  only two GPUs were used by the solver. The same rank/GPU placement was verified
  in every case: rank 0 on bus 0000:99:00.0, rank 1 on 0000:ad:00.0. Absolute
  timings should not be compared across allocations/physical GPU pairs as if
  only the executable had changed.

| Pair | Run order | Before s/step | After s/step | After minus before |
|---|---|---:|---:|---:|
| 1 | old, new | 1.823146532 | 1.844432112 | +1.167519% |
| 2 | new, old | 1.893943873 | 1.822543843 | -3.769913% |
| 3 | old, new | 1.951627608 | 1.845345833 | -5.445802% |
| 4 | new, old | 1.854028758 | 1.850176425 | -0.207782% |

- Median timestep before: 1.873986315 s; after: 1.844888973 s. Median paired
  percentage change is -1.988847%; geometric-mean paired change -2.100073%.
  The new code is faster in three pairs and slower in one. All four pairs are
  included; none were removed as outliers.
- Approximate 95% interval on the geometric-mean change: [-6.864835%, +2.908453%].
  This uses Student-t on four paired log ratios, df=3, and assumes approximately
  normal independent pair differences. Four pairs provide limited precision;
  this is not an equivalence test and does not prove unchanged performance.
- Conclusion: yesterday's single-pair +3.17% slowdown did not reproduce
  consistently. These measurements do not establish a systematic slowdown or
  speedup. The observed spread is larger than a small version effect; do not
  advertise the negative point estimate as a verified optimization.
- Timing-on whole-process medians: old 104.18 s, new 103.055 s. Single off
  controls: old 103.52 s, new 102.22 s, giving rough on/off differences +0.638%
  and +0.817%. These include startup/final I/O and use only one off control per
  version; they are not corrections applied to the primary RK-region results.
- Median forcing/dealias region: old 32.408585 ms/step, new 31.722253 ms/step.
  Diagnostics: old 1.922681 ms/step, new 1.901092 ms/step. Complete region details
  and responsible ranks are retained. Overlapping region times are not additive;
  GPU-event-only regions remain zero in these GPU-timing-disabled builds and
  must not be interpreted as zero operation cost.
- Assigned-GPU active samples (utilization >=50%, five-second cadence) have
  median SM clock 1380 MHz in every run. Most samples are exactly 1380 MHz;
  one new-1 sample is 1357 MHz. Active sampled temperatures range 42..54 C.
  No sustained clock reduction is apparent at this sampling resolution. This
  does not identify the source of timing variation; CPU placement/NUMA, MPI and
  other runtime variation were not separately isolated.
- cuobjdump resource usage was collected on the login node, outside the GPU
  timing workload. All 46 common functions have identical reported register,
  stack, shared and local memory usage. New general-cutoff kernels/helpers are
  present in the new executable but are not used by the k_f=2 fast path. These
  static resource measurements are not a performance-causality test.
- Configurations match after normalizing output root and the intentional on/off
  timing switch. Compiler flags/definitions match old/new for each variant.
  Input and executable hashes are unchanged before/after. Successful solver
  logs have no unexpected CUDA, MPI, HDF5 or configuration errors.
- Scalar statistics and budget files are byte-identical across all ten cases.
  Probes, full final fields and step-50 checkpoints pass exact h5diff comparisons.
  Spectra pass rtol=1e-12, atol=1e-14; maximum absolute difference is
  8.673617379884035e-19. The prior first-50-step ground-truth regression remains
  valid for these same executables; no ground-truth file was altered.
- Collection/analysis commands after completion: `python3 collect.py` on the
  cluster; download `paired-results.tar.gz`; locally run `analyze.py`,
  `telemetry.py`, and `plot.py` in the evidence directory. The analysis-only
  configuration normalizer was corrected to stay inside the timing group;
  no run.conf or solver output was changed to resolve that analysis mismatch.
- Saved locally: `paired-timings.csv`, `region-timings.csv`, `timing-analysis.json`,
  representative `timings.csv`, `timing-comparison.png`, GPU/kernel-resource
  reports, `manifest.json`, scripts and the small `paired-results.tar.gz` archive.
  The representative breakdown is from the new run closest to the new median.
  Per-case full timing CSVs retain all repeats and responsible ranks.
- Full fields/checkpoints remain in the remote cases; the local archive omits
  them. Only the relevant GPU/rank/thread environment fields are retained in
  provenance. All run artifacts remain ignored by Git. No solver change,
  commit or push was performed for this benchmark.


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

## Directional correlation validation follow-up (2026-11-13)

- Production update (2026-11-13): job56242056 ran on gvqc0002 for5:55
  and failed in the independent reference reader after the negative-damping
  enabled/disabled scalar/budget/state/metadata/probe preservation checks passed.
  h5dump temporary export supplied only512MiB rather than the dataset's514MiB,
  so NumPy could not reshape it. Actual HDF5 datasets have correct shape
  (512,512,514), verified read-only. No covariance tolerance was changed.
  Reference reader now validates shape/type and reads complete float32 arrays
  directly through HDF5, avoiding temporary binary exports. Both existing
  N32 reference cases rechecked with unchanged errors; the new N512 reader
  matches a complete scratch h5dump export exactly. Solver sources/binaries
  are unchanged. Production resume job56276764 reuses completed cases only after
  exact config/exit-state checks and repeats comparisons, then runs all remaining
  cases. Full N512/ground-truth validation remains pending. Evidence:
  runs/directional-correlation-20261111/reader-recheck-20261113.json and original
  validation-56242056.log. Long Alvelius job56118625 remains unchanged/pending.
- At the user's request, queued a fresh complete N512 redo on2026-11-13:
  job56278053 replaces pending resume job56276764 (cancelled after successful
  submission). HIT_VALIDATION_RESUME is explicitly empty; solver trajectories
  and all output comparisons rerun from scratch, with the corrected direct-HDF5
  reference reader. The N32 smoke pass remains valid; no solver source changed.
  This job is queued, not numerically validated. The Alvelius long job56118625
  remains untouched. A test-only Slurm estimate for a new29min two-V100 job
  returned2026-11-19 09:42:13 CET; it did not submit an Alvelius segment chain.

## Validate directional correlations on JUPITER (2026-11-13; accepted)

- User approved up to216 core-hours before access/submission: one288-core
  GH200 node for up to15min N32 plus30min N512. Training account training2659,
  user weckesser1. Quota read-only check showed141737.84 core-hours available.
- Isolated scratch root /e/scratch/training2659/weckesser1/hit-correlation-20261113;
  sources/baseline/inputs and readonly run-55580608 output copies SHA256 recorded.
  /e/scratch is compute-accessible; the login-only /p/scratch path is not used.
  Current modified source plus parent409838a baseline built natively on ARM
  with CUDA arch90, Release, GCC13.3.0, OpenMPI5.0.5, CUDA12.6, HDF5 1.14.5,
  CMake3.30.3, Stages/2025 (the existing JUPITER launcher software stack).
  All N32 timing off/on/GPU variants and analytic fixture compile successfully.
- Queued smoke2879373 (15min); N512 has NOT been submitted or built yet.
  Tests use four compute ranks, analytic partitions1/2/4, and one writer in
  the IO fixture. Production will use four compute ranks plus one host writer,
  with fixed NUMA-local CPU affinity and GPU-direct nonblocking communication.
- Independent reference uses the module-provided h5py/HDF5 reader, validates
  float32 dataset shape, and retains the same NumPy/direct-product tolerances.
  Same-platform old/new preservation is checked exactly where existing tests
  require it. Historical V100 comparisons are separately reported with exactness
  and original1e-12/1e-14 tolerance errors; cross-platform differences will NOT
  be labeled a passed strict historical regression or normalized away.
- Evidence and launchers: runs/jupiter-correlation-20261113. No completed GPU
  numerical validation or measured performance claim at this point. No source
  commit/push or change to the Lichtenberg jobs.

- N32 completed: JUPITER job2879373, node jpbo-011-18, 172s allocation,
  288 billed cores =13.76 core-hours. Full smoke suite PASSED: analytic GPU
  fixture on1/2/4 MPI ranks; both forcing methods; enabled/disabled/missing
  group; independent cadence; timing off/on/GPU; asynchronous writer; continuous
  versus resumed state/output; invalid type/cadence/path rejection.
  Scalar/budget/final state/metadata/probes match the native parent exactly;
  shell-spectrum maximum error1.39e-17 within existing1e-12/1e-14 tolerance.
  Direct physical-product covariance errors <=5.61e-16; NumPy iFFT covariance
  errors <=2.23e-16, normalized correlation <=9.44e-16. Tiny evolved-field
  imaginary residual is reported separately (<=8.98e-9), not hidden in tolerance.
- Commands: ssh jupiter 'cd /e/scratch/training2659/weckesser1/hit-correlation-20261113;
  bash build.sh 32'; sbatch --parsable --time=00:15:00 job.sh smoke.
  Only after smoke-passed.txt=PASSED: bash build.sh 512;
  sbatch --parsable --time=00:30:00 job.sh production (job2879457).
- First N512 allocation2879457 ended after205s (16.40 core-hours) in the
  historical-comparison harness: it incorrectly expected50 energy-budget rows,
  although budget.every=5 produces10 rows. All analytic, independent correlation,
  same-platform preservation and timing-variant cases had completed successfully
  before that assertion. Corrected only the harness expectation (flow50,budget10).
  Resume job2879599 rechecks source hashes, cached config/exit/outputs, analytic
  tests and numerical comparisons before running the remaining native baseline
  control. No solver change or tolerance relaxation. Full result remains pending.

- JUPITER validation finished: resume2879599 COMPLETED,160s/12.80 core-hours,
  node jpbo-012-48. Total including the failed harness attempt:537 allocated
  seconds *288 cores /3600 =42.96 core-hours (approved limit216). No further
  jobs submitted. Evidence downloaded to runs/jupiter-correlation-20261113:
  smoke-summary.json, production-summary.json, result.json, accounting.txt,
  configs, compile logs, analytic/solver logs, statistics, timing CSVs and job
  provenance. Full velocity/checkpoint files remain in the isolated scratch root.
- N512 directional correlation checks PASSED for both forcing methods at
  steps0,5,...45; analytic CUDA fixtures on2/4 MPI ranks passed every signed bin
  and lag. Independent NumPy spectral projection plus1D iFFT maximum errors:
  power2.765e-14, covariance6.218e-14, normalized correlation1.201e-14.
  Tolerances remain power rtol2e-12/atol2e-13; covariance/rho
  rtol2e-11/atol2e-12. Direct physical products are checked atN32, notN512;
  the latter reference uses saved full checkpoint Fourier fields. Imaginary
  residual <=3.33e-10 is separately reported. Layout: four GH200 compute GPUs
  on one node, four compute ranks plus one CPU writer, GPU-direct nonblocking
  pipeline, batch_peers1. Fixed NUMA-local CPU binding; original production
  N512/RES2/CFL0.5, diagnostics every5, probes every1, first50steps.
- Same-platform native parent409838a versus modified solver: scalar CSV,
  budget CSV, final velocity/state/metadata and probe datasets EXACT with
  correlation enabled or disabled, both forcings and all three timing builds.
  Shell spectra within existing1e-12/1e-14 tolerance. Original full-field input
  control also matches native old executable exactly for those exact outputs.
- Historical ground-truth source remains readonly gound_truth/run-55580608.
  Strict historical V100 regression DID NOT PASS on JUPITER: scalar values
  differ only by rounding (TKE <=2.23e-15; all scalar columns pass existing
  tolerance), shell energy <=8.68e-19, probe velocity/time/dt/step/phase exact,
  positions differ <=1.12e-16. Differenced budget dk_dt/residual amplify the
  roundoff to2.786e-12, exceeding the existing1e-12/1e-14 comparison for some
  entries. No tolerance relaxed or reference normalized. Native old/new exact
  agreement demonstrates no diagnostic-induced solver change on JUPITER, but
  cannot replace the required strict V100 regression. Overall status explicitly
  CORRELATION_PASSED_HISTORICAL_DIFF; Lichtenberg N512 job56278053 remains the
  pending historical-platform check. Feature is not declared ready to commit.
- Measured short-run timings (max over compute ranks; warmup10): correlation
  disabled RK33.7597ms/step (rank1), enabled38.0309ms/step (rank2), correlation
  total21.6094ms/sample (rank0, eight measured samples), MPI11.1834ms/sample
  (rank2), output2.55391ms/sample (rank0). GPU-timed local iFFT0.005684ms/sample
  (rank0). Regions overlap and must not be added. Matched enabled cases with
  identical checkpoint/output cadence took10.7004s timing-on,10.6161s off,
  10.6689s GPU-timing on from launcher start to exit; observed on/off difference
  +0.79%. These are single short sequential validation measurements including
  startup/final writes, not a reliable speedup/overhead benchmark. Raw per-rank
  maxima/responsible ranks retained in result/performance/timings.csv and result.json.
- Resume command: sbatch --parsable --time=00:30:00
  --export=ALL,HIT_VALIDATION_RESUME=cases512-1 job.sh production.
  All solver sources remain as originally snapshotted; no commit/push performed.
  Lichtenberg long Alvelius job56118625 and correlation job56278053 untouched.

## Accept directional correlation validation for commit (2026-11-13)

- Commit subject: `Add optional directional spatial velocity correlations`.
- User explicitly instructed: "take this as passed and comit the changes" after
  reviewing the JUPITER N32/N512 results and historical-platform differences.
  The user accepts the completed JUPITER validation as sufficient for this commit,
  overriding the requirement to await a strict historical V100 pass for this change.
- Accepted result: analytic/direct-product and checkpoint-reference correlation
  checks pass for both forcing methods; unaffected solver outputs match the native
  parent exactly on JUPITER. Historical V100 differences and their measured errors
  remain recorded above; acceptance does not turn them into an exact-match result.
  No tests, tolerances, ground-truth data or solver behavior changed for acceptance.
- Commit includes the diagnostic, independent runtime flag, output protection,
  timing regions, analytic/reference tests and directly related documentation.
  Run directories, unrelated working files and operational Alvelius extension notes
  are excluded. No push requested. The queued Lichtenberg jobs remain untouched.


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
