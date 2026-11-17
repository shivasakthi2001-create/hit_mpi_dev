# Jannis test, benchmark and run record

This file preserves standalone validation campaigns, performance/profiling tests,
production-run operations and post-processing studies. Implementations and their
directly related validation summaries remain in
[jannis_implemented.md](jannis_implemented.md).

Existing entries below were moved verbatim. Historical queued/pending updates
are retained; read their later completion or acceptance notes for final outcomes.

## Run index

- [Establish the current dev timing baseline (2026-11-02)](#dev-timing-baseline-20261102)
- [Repeat the default-cutoff timing comparison (2026-11-03)](#forcing-cutoff-timing-20261103)
- [Extend the pending Alvelius allocation (2026-11-12)](#alvelius-allocation-20261112)
- [Directional correlation validation follow-up (2026-11-13)](#correlation-validation-follow-up-20261113)
- [Validate directional correlations on JUPITER (2026-11-13; accepted)](#correlation-jupiter-validation-20261113)
- [Accept directional correlation validation for commit (2026-11-13)](#correlation-validation-acceptance-20261113)
- [Compare one versus four JUPITER checkpoint writers (2026-11-13; pending)](#checkpoint-writer-comparison-20261113)
- [Remove completed JUPITER test snapshots (2026-11-13)](#test-snapshot-cleanup-20261113)
- [Launch the Alvelius production run on JUPITER (2026-11-13)](#alvelius-production-20261113)
- [Continue JUPITER Alvelius for another60000steps (2026-11-13)](#alvelius-continuation-20261113)
- [Enable GPU timing for the prepared Alvelius continuation (2026-11-16)](#gpu-timing-validation-20261116)
- [Profile the four-GPU/four-writer timestep with Nsight Systems (2026-11-16)](#nsight-profiling-20261116)
- [Plot the complete180000-step Alvelius run (2026-11-16)](#alvelius-180k-plots-20261116)
- [Assess180k stationarity and component-spectrum separation (2026-11-16)](#alvelius-stationarity-analysis-20261116)
- [Inspect the spectral cutoff and component-spectrum overlap (2026-11-16)](#spectral-cutoff-analysis-20261116)
- [Plot total/component energies in2-time-unit windows (2026-11-16)](#energy-window-plots-20261116)
- [Recommend one-point PDF sampling from the180k run (2026-11-16)](#velocity-pdf-sampling-study-20261116)

<a id="dev-timing-baseline-20261102"></a>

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

<a id="forcing-cutoff-timing-20261103"></a>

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


<a id="alvelius-allocation-20261112"></a>

## Extend the pending Alvelius allocation (2026-11-12)

- Operational run configuration only; no solver source/binary change or commit.
  At the user's request, job 56118625 keeps its original 12-hour wall request
  and waiting age. Its runtime config was atomically changed from end time
  1.9413104163560338 / 50000 additional steps to time=100.0 / max_steps=1000000,
  so the existing Slurm limit rather than the two-initial-turnover target is
  expected to end the run. Checkpoints remain every 1000 completed steps.
- Verified unchanged scheduler fields: job ID, submission/eligible/accrual times,
  wall limit, partition, resources, nice, QoS and account. No hold/release,
  cancellation or resubmission. Original config is backed up on the cluster;
  exact before/after record and new SHA256 are under
  runs/forcing-two-turnovers-20261109/extension-20261112/record.json.
- Limitation: the current executable has no wall-time-aware graceful stop.
  Slurm TIMEOUT is expected if the wall limit is reached; a final field and
  final checkpoint are not guaranteed. Use the most recent complete periodic
  checkpoint, and inspect the final diagnostic files after termination.
  No claim of validation of the still-pending long Alvelius trajectory is made.
- Superseding run-setting update (2026-11-12 10:48 CET): user selected
  max_steps=45000 instead of the previous1000000, to allow normal solver
  shutdown before the12h allocation ends. time=100.0 remains a numerical
  safeguard, so the earlier two-turnover endpoint does not stop it early.
  Final checkpoint and field writing remain enabled; periodic checkpoints
  every1000 steps. Estimate11.5h at0.92s/step, with no guaranteed completion
  time if performance changes. Job56118625 stays queued with identical
  ID, submission/eligible/accrual times, resources, wall limit, account/QoS/nice.
  No scheduler mutation, hold/release, binary/source change or resubmission.
  Local/cluster config SHA256 verified against
  runs/forcing-two-turnovers-20261109/extension-20261112/45000-steps-record.json.
<a id="correlation-validation-follow-up-20261113"></a>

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

<a id="correlation-jupiter-validation-20261113"></a>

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

<a id="correlation-validation-acceptance-20261113"></a>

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


<a id="checkpoint-writer-comparison-20261113"></a>

## Compare one versus four JUPITER checkpoint writers (2026-11-13; pending)

- User requested four writers, one per GPU on its paired Grace CPU, compared
  with the previous shared-writer timing. No solver source change or rebuild:
  use SHA256-verified N32/N512 on/off/GPU binaries from the accepted JUPITER
  correlation validation (source now committed as d293766).
- Isolated root /e/scratch/training2659/weckesser1/hit-writer-comparison-20261113;
  local launchers/evidence runs/jupiter-writer-comparison-20261113.
  Job2880365 requests one GH200 node,288 billed cores,15min (maximum72 core-hours)
  on booster/training2659. No change to Lichtenberg queued jobs.
- Planned order: N32 both forcings, all timing builds, exact checkpoint/state/
  probe/scalar preservation, continuous versus resumed parallel-written restart;
  gate N512 on smoke success. N512 first50 steps, Alvelius three alternating-order
  paired repetitions per layout at checkpoint intervals5 (previous test) and1000
  (long-run cadence), matching timing-off controls, parallel-checkpoint restart,
  and original full-field historical-reference comparison.
- Rank0..3 are compute, bound to core0 of GPU0..3 CPU NUMA domains discovered
  by nvidia-smi topo -C. With four writers, rank4..7 each bind to a separate
  core1 on their paired GPU's Grace CPU; one-writer control uses GPU0 core1.
  GPU-direct nonblocking communication, batch_peers1, four GPUs, fixed binaries,
  same statistics/correlation/probe cadence and full checkpoint format.
  Numerical validation and performance results remain pending.

- COMPLETED: job2880365 on jpbo-007-47,379 allocated seconds,288 billed cores,
  exit0:0,30.32 core-hours. No solver code/configuration defaults or queued
  Lichtenberg jobs changed; no commit/push requested for this test.
- N32 smoke PASSED before N512 started: negative damping and Alvelius, timing
  on/off/GPU builds, serial one-writer versus parallel four-writer HDF5 outputs,
  all periodic/final checkpoint datasets, final velocity, metadata, scalar/budget
  CSVs and probe datasets. Restart6 continuous versus3+3 resumed steps gives
  exact final state/checkpoint datasets for four writers.
- N512 first50-step writer comparison PASSED: three alternating-order one/four
  writer pairs at each checkpoint interval5 and1000, timing-off controls for
  each layout/cadence; exact scalar/budget/state/metadata/probe/checkpoint
  datasets in every pair. Directional CSVs satisfy rtol2e-11/atol2e-12; shell
  spectra rtol1e-12/atol1e-14. N512 four-writer checkpoint25 resumed to50 gives
  exact continuous final state and checkpoint, including forcing/history state.
  Original full-field first50 case also matches exactly between writer layouts.
- Readonly run-55580608 historical comparison reproduces the already accepted
  JUPITER/V100 differences: scalar columns pass1e-12/1e-14 (TKE2.23e-15), shell
  energy <=8.68e-19, budget derivative/residual max2.786e-12 fails that original
  strict tolerance. Recorded as a historical difference, not silently relabeled
  exact. User's prior explicit platform-difference acceptance retained; no
  ground-truth changes or tolerance relaxation. Summary status specifically
  PASSED_WRITER_COMPARISON, not a new strict V100 exact-match claim.
- Verified every launched rank in28 solver cases against recorded CPU topology.
  Compute rank0..3 uses CPU0/72/144/216, one on each GPU's paired Grace CPU NUMA
  domain0/1/2/3. Four writer rank4..7 uses separate CPU1/73/145/217 in matching
  domains; shared writer uses CPU1. GPU CPU affinity from nvidia-smi topo -C
  matches topo -m and lscpu; taskset enforces the binding. Writer ranks hide GPUs.
- Reproducible commands: copy benchmark.py/rank-launch.sh/job.sh to the isolated
  scratch root; sbatch job.sh (booster/training2659,8 reserved MPI tasks,4 GPUs,
  whole node). Driver uses mpirun --bind-to none --oversubscribe -np5 or8 with
  HIT_IO_RANKS=1 or4. Reuses prior SHA256-verified binaries built with Release,
  CUDA arch90, GCC13.3.0/OpenMPI5.0.5/CUDA12.6/HDF51.14.5, timing on/off/GPU
  variants. Configurations NSS512/RES2/CFL0.5, Alvelius, GPU-direct nonblocking
  batch_peers1, all diagnostics every5/probes every1, full checkpoints.
- Medians of three same-node paired runs, checkpoint.every5 (one -> four):
  RK timestep38.1409 ->38.1248ms (responsible compute rank2), network per
  checkpoint165.507 ->25.0319ms (rank0), disk212.279 ->79.8725ms (writer timing
  attributed through compute rank0 ->rank2 for the median sample). Disk ranges
  one209.87..256.94ms, four68.17..87.75ms; network ranges165.20..166.10ms versus
  24.99..25.22ms. Post-warmup run_total (40steps + cleanup/final output)
  3.70611 ->2.20790s (rank0),40.4% shorter. Whole-launch median including MPI
  startup/all50steps/final output12.1382 ->11.6045s, only4.4% shorter. Do not
  confuse the post-warmup timer with complete job wall time.
- At checkpoint.every1000, N51250-step tests contain no periodic checkpoint,
  only final: RK38.0776 ->38.0927ms (rank2), run_total2.21998 ->2.21167s
  (rank0,0.37% shorter), effectively unchanged within observed variation.
  Whole-launch time10.6849 ->11.6014s includes higher rank-launch overhead.
  A sustained45000-step speedup with checkpoint.every1000 is NOT established.
  Four writers improve checkpoint throughput; they do not accelerate GPU RK/FFT.
- Matching timing-disabled controls also pass exactly. Observed launch-to-exit
  timing-on versus off differences: previous-test -2.29% (one), -3.35% (four),
  long-run +0.85% (one), -3.49% (four). Negative values reflect short-run startup/
  I/O noise, not negative instrumentation cost; these measurements cannot resolve
  small timing overhead. Timers overlap and must not be summed.
- Evidence downloaded: runs/jupiter-writer-comparison-20261113/summary.json,
  timing-comparison.json, placement-verification.json, accounting.txt, all
 28 configurations/logs/timing CSVs, CPU/GPU topology, modules, allocation and
  hardware. Full checkpoint/field HDF5 files remain in isolated JUPITER scratch.
  Analysis command: python runs/jupiter-writer-comparison-20261113/analyze.py.


<a id="test-snapshot-cleanup-20261113"></a>

## Remove completed JUPITER test snapshots (2026-11-13)

- User requested deletion of unneeded snapshots while preserving statistics and
  timings. Scoped to completed hit-correlation-20261113 and
  hit-writer-comparison-20261113 JUPITER test roots; no active training-account
  jobs at cleanup. Lichtenberg runs, source/builds/binaries, initial inputs and
  readonly historical ground truth untouched.
- Deleted227 generated full-field/checkpoint HDF5 files,249034715036 bytes
  (231.93GiB). Roots now2.8GiB and96MiB respectively. Retained617 case files:
  all scalar/spectral/correlation CSVs, timings, probe HDF5, logs/configs/receipts.
- Before deletion, backed up all retained case files locally to
  runs/jupiter-snapshot-cleanup-20261113/retained-diagnostics.tar.gz (32992544
  bytes), verified archive SHA256 and every member against recorded original
  hashes. Reverified all617 remote retained file hashes after deletion.
  Snapshot manifest, exact paths/sizes, backup hashes and completion receipt:
  plan.json/result.json in that folder and isolated JUPITER cleanup root.
- Completed full-state comparisons remain recorded; rerunning independent
  checkpoint-reference comparisons will require regenerating deleted test
  fields. Initial fields and numerical statistics needed for ordinary analysis
  remain available. No solver change or commit/push.


<a id="alvelius-production-20261113"></a>

## Launch the Alvelius production run on JUPITER (2026-11-13)

- After N32/N512 storage validation, committed/pushed4b31d10 to origin/dev:
  `Separate rolling restarts from retained snapshots`. Only that behavior and
  its tests/docs committed; unrelated operational notes/user files preserved.
- User requested a sub-hour JUPITER Alvelius run, restart every1000 and retained
  snapshot every5000. Submitted job2881803 on booster/training2659, one GH200
  node, four GPUs/compute ranks plus four paired Grace CPU writers, eight MPI
  ranks, one-hour wall limit.60000 additional steps, time100.0, expected38..50min
  from short-run measurements; conservative estimate183..240 core-hours, cap288.
- N512/RES2/CFL0.5; Alvelius P1, seed1000,kf2,kmax2,kpeak1.5,sigma0.5; same
  projected-reduced initial field and direct symmetry as validated tests.
  GPU-direct pipeline/nonblocking/batch_peers1. Scalar/budget/component spectra
  and directional correlations every5;256 probes every1. Timing-on/GPU-timing-off,
  warmup10; aggregate CSV on completion. Full rolling checkpoint every1000 with
  write_final=true; snapshots every5000. At60000, final snapshot and restart share
  one inode. Independent legacy final-field dump disabled to avoid duplicate data.
- Root /e/scratch/training2659/weckesser1/hit-alvelius-60000-20261113;
  local config/job/receipts runs/jupiter-alvelius-60000-20261113.
  Executable copied byte-for-byte from validated build512-on, SHA256
  8346006a1acd88ea4c85704c424b148467ef7b49f155187792a11e8a41a1853f.
  Config and input hashes recorded locally/remotely; launch verifies binary/config
  hashes and fresh output root, records actual allocation/modules/hardware/affinity.
  Initial status pending Priority. Submission is not completed production validation.
  Lichtenberg Alvelius job56118625 remains unchanged; no cancellation/resubmission.

- Launch correction: original production job2881803 started2026-11-13 12:21:35
  CET, failed12:22:04 after29s (2.32core-hours), exit127:0 BEFORE mpirun/solver:
  /usr/bin/time does not exist on JUPITER compute nodes. Binary/config SHA checks
  passed; no result directory or simulation state was produced. Preserved failed
  attempt metadata/logs/job script under attempts/2881803. Replaced only the
  optional external timing wrapper with Bash builtin time (TIMEFORMAT=%R),
  syntax-checked and resubmitted as2885567. Same source4b31d10, binary/config/input
  hashes,60000steps,one-hour limit,four GH200s/four paired writers,restart1000,
  snapshot5000. No solver recompilation or configuration change. External maxRSS
  wrapper measurement is omitted; Slurm accounting remains available.

- Successful production startup verified: replacement2885567 RUNNING on
  jpbo-008-05, allocation start2026-11-13 16:26:00CET, script16:26:25+01:00.
  Progress past11375steps; scalar/budget outputs finite, Alvelius power near1.
  Checkpoint9000/10000 acknowledgements successful; retained snapshots5000/10000
  exist with distinct preserved inodes as rolling restart advances. Eight ranks
  have the intended paired Grace CPU placement; no error/abort/failed messages
  observed in solver.log. This verifies startup/progress, not final completion.

- Production COMPLETED:2885567 exit0:0 at2026-11-13 17:05:00CET after39:00
  allocation (187.20 core-hours). All60000 steps completed normally, final
  simulation time9.1451217900030315; solver reports mean0.038249s/step.
  Bash launch timer2311.393s. All12 snapshots saved; final restart and snapshot
  60000 share inode206376930704 with link count2, each1616908468bytes logically.
  Final checkpoint acknowledgement succeeded; performance/timings.csv exists.
  Full fields/statistics remain on JUPITER; no production output deleted.


<a id="alvelius-continuation-20261113"></a>

## Continue JUPITER Alvelius for another60000steps (2026-11-13)

- User requested an additional60000steps after successful job2885567. Submitted
  continuation2886176, global step60000 ->120000, same validated binary/source
  4b31d10 and all forcing/numerical/output settings. One GH200 node/four GPUs,
  four paired Grace CPU writers, booster/training2659, one-hour wall limit.
  Rolling restart every1000, snapshots every5000 (65000..120000), all statistics
  every5, probes every1, fresh timing report after relative10-step warmup.
- Full restart at step60000/time9.1451217900030315 verified read-only: all three
  (512,512,514) float datasets and forcing/history metadata present. A hard link
  restart-input.00060000.h5 preserves the immutable parent snapshot as the child
  input without copying1.506GiB. New rolling output goes in a separate result root;
  parent statistics/fields/timings are unchanged. max_steps=60000 means additional
  steps, not global endpoint; absolute time safeguard remains100.0.
- Root /e/scratch/training2659/weckesser1/hit-alvelius-120000-20261113;
  local config/launchers/provenance runs/jupiter-alvelius-120000-20261113.
  Reuses corrected Bash builtin timing wrapper, verifies binary/config/restart
  SHA256 at launch, checks final snapshot00120000 and timing outputs. No source
  change, new commit or rebuild. Submission is not a completed-run validation.

- Continuation2886176 COMPLETED exit0:0 on2026-11-13,17:25:17..18:04:06CET,
  elapsed38:49/186.32core-hours; global step120000, simulation time18.0335004164.
  Whole-run plots generated2026-11-16 in
  statistics-and-plots/jupiter-alvelius-120000-whole-run-20261116:
  twelve-page PDF,PNG/SVG,individual scalar plots,ZIP and reproducible scripts.
  Concatenated24000 scalar/budget samples and120000 probe samples; verified
  strictly increasing clocks/global counters, identical probe positions and no
  reset of cumulative input/turnovers. Last scalar sample119995 at18.0328204922,
  accumulated turnovers21.4290. Restart at9.1451217900 marked on time plots.
  Large spectral/correlation CSVs streamed read-only on JUPITER; physical-time
  averages and selected curves exported, original files untouched. Temporal ACF
  recomputed across the joined probe series and its latter physical-time half.
  Segment rank-maximum timing measurements plotted separately, not falsely
  summed as a global rank maximum. User requested clearer background grids:
  major/minor grids added to the full-run report, PNG/SVG and individual plots.

- Whole-run stationarity/isotropy analysis saved2026-11-16 in the whole-run
  plot folder/analysis. Physical-time windows show near input/dissipation balance,
  with late-window K/L drift and limited independent large-scale realizations;
  no formal claim of fully converged stationarity. Latter-half component variance
  ratios[0.9664,0.9863,1.0472]; shell10..30 imbalance<0.44%; nine gradient
  variance isotropy predictions agree within0.372%, using recorded nu.
  Off-diagonal stresses unavailable; full tensor/rotational isotropy unproven.
- Added rank-role timestep and asynchronous checkpoint flow diagrams from RK3/F,
  probe/diagnostic and writer-service source, annotated with segment2 timing
  averages and segment1 disk comparison. Clearly distinguish max per-rank mean
  from individual-event maxima, nested/overlapped regions, CUDA-event timing
  disabled and writer times returned via paired compute ACK. Original simulation
  statistics, source code, executables and queued jobs unchanged; no commit/push.

<a id="gpu-timing-validation-20261116"></a>

## Enable GPU timing for the prepared Alvelius continuation (2026-11-16)

- Operational build/configuration update at the user's explicit request; no solver
  source change, new commit or push. Prepared long run remains NOT SUBMITTED.
  Run root: /e/scratch/training2659/weckesser1/hit-alvelius-180000-20261116.
  Source kept at4b31d10a0f9e767397d7e3b287f96f84f5a622ed, matching the prior run;
  only performance.timing.gpu changes false -> true. NSS512,RES2,CFL0.5,
  Alvelius parameters and full step120000 restart state remain unchanged.
- Built from an exact git archive, in isolated
  /e/scratch/training2659/weckesser1/hit-gpu-timing-restart-20261116.
  CMake Release, CUDA arch90, GCC13.3.0, OpenMPI5.0.5, CUDA12.6,
  HDF5 1.14.5, Stages/2025. General timing on, GPU timing on, NVTX off.
  Commands: bash build.sh 32; sbatch job.sh smoke;
  only after smoke-passed.txt=PASSED: bash build.sh 512;
  sbatch job.sh production. Exact scripts/configs/build logs retained as evidence.
- N32 smoke2933913 PASSED,106s allocation: both forcing methods50steps,
  normal versus GPU-timed builds, plus25normal+25GPU-timed restart versus
  continuous GPU-timed50step state. Four compute ranks/four writers on one
  GH200 node, each writer on its paired Grace CPU. No CUDA/MPI/HDF5/config errors.
- N512 validation2934048 PASSED,191s allocation, after the N32 stage passed.
  Three alternating-order pairs of50additional steps from the user's full
  step120000 checkpoint compare old normal-timing binary against new GPU build;
  additional25normal+25GPU restart matches continuous50step state. Full rolling
  checkpoint, snapshots, velocity/state/forcing metadata and probe data are exact;
  scalar/budget CSVs exact, spectra and directional correlations pass existing
  tolerances (shell rtol1e-12/atol1e-14, correlation rtol2e-11/atol2e-12).
  GPU-event timer rows have nonzero calls/times and compute-rank maxima/rank IDs.
- Original full-field first50 regression was repeated against readonly
  gound_truth/run-55580608 copies: normal versus GPU-timed builds are exact for
  scalar/budget/state/probes. Historical V100 differences remain those previously
  accepted by the user: scalars/shell spectra pass existing tolerance; budget
  derivative/residual differs by2.786e-12 and exceeds strict tolerance; probe
  velocity/time/dt/step/phase exact, positions <=1.12e-16. No tolerance or reference
  changed. This is not a claim of a new exact historical-platform pass.
- Matched short-run timing: three50step samples, warmup10, identical4GPU/4writer
  affinity, diagnostics and test checkpoint cadence. Median rank-maximum RK step
  38.28515975ms normal versus38.55932425ms GPU events (+0.716%). Overlapped timer
  regions are not additive; startup/final-I/O wall times varied and are not used
  to infer instrumentation overhead. No full-length benchmark claim. Allocation
  cost total(106+191)*288/3600 =23.76 core-hours.
- Installed the tested GPU-timed binary under the existing hitMPI512-on name;
  regenerated binary/config SHA256 records and updated planned-run.json,
  preparation-checks.json and README.txt. Original prepared files backed up only
  inside the isolated test root. Prepared folder has no result/ or submitted job;
  max_steps60000, absolute target180000, time100, one-hour wall request,
  snapshots5000, rolling checkpoints1000, statistics5 and probes1 retained.
- Evidence: runs/jupiter-gpu-timing-restart-20261116/evidence.tar.gz,
  smoke-summary.json, production-summary.json, jobs.json, accounting.txt,
  installation.json and build/config/provenance records. Tests are separate from
  the long run; no sbatch was executed for the prepared180000 continuation.


<a id="nsight-profiling-20261116"></a>

## Profile the four-GPU/four-writer timestep with Nsight Systems (2026-11-16)

- Completed operational profiling at the user's request; no solver source,
  production binary, long-run configuration, commit or push changed. Source
  dev4b31d10a0f9e767397d7e3b287f96f84f5a622ed. N512 binary SHA256
  8346006a1acd88ea4c85704c424b148467ef7b49f155187792a11e8a41a1853f.
- Remote root /e/scratch/training2659/weckesser1/hit-nsight-20261116;
  local scripts/evidence in runs/jupiter-nsight-20261116; user artifacts in
  statistics-and-plots/jupiter-nsight-512-20261116. Nsight2025.3.1.90,
  Stages/2025,GCC13.3,OpenMPI5.0.5,CUDA12.6,HDF51.14.5. CMake Release,
  CUDA arch90,NSS32/512,RES2; existing timing ON,GPU-event timing OFF,NVTX OFF.
  Build caches, complete case configurations, commands and affinity are archived.
- Existing solver NVTX ranges call cudaDeviceSynchronize and would alter the
  GPU-idle question. Kept that mode disabled. Added a separate run-local preload
  helper labeling existing PMPI calls, CFL reductions and completed-step printf
  with NVTX; no CUDA calls, extra MPI collectives, barriers or solver changes.
  Build: mpicc -shared -fPIC -O2 -Wall -I$EBROOTCUDA/include profile_pmpi.c
  -ldl -o libprofile_pmpi.so. PROFILE_SHIM and PROFILE_START_STEP are explicit
  run-script controls; hashes recorded. Preserved Nsight's own LD_PRELOAD.
- Used one nsys collector before single-node mpirun for one shared clock across
  all8 ranks/4 GPUs. Accounttraining2659,booster1 exclusive node,4 GH200;
  compute0..3 bound to Grace cores0,72,144,216; paired CPU writers4..7 to
  cores1,73,145,217. HIT_IO_RANKS=4, production GPU-direct/nonblocking pipeline.
- Initial builtin MPI-injection trial2934277 failed in MPI_Comm_split before
  timestepping (MPI_ERR_COMM); unprofiled/adapter controls passed. Retained the
  failed evidence, removed builtin MPI injection, used PMPI NVTX ranges instead.
  N32 smoke2934532 PASSED before N5122934586 PASSED. Commands:
  sbatch job.sh smoke; after smoke-passed.txt=PASSED, sbatch job.sh production.
  Full flags: nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none
  --osrt-threshold=10000 --cuda-event-trace=false --gpu-metrics-devices=none
  --force-overwrite=false --wait=all --export=sqlite --output=CASE/trace
  mpirun --bind-to none --oversubscribe -np8 rank-launch.sh BINARY.
- N32 compared20 steps ordinary/adapter/profile. N512 repeated original first50
  full-field ground case versus the accepted JUPITER reference under
  hit-correlation-20261113/cases512-1/ground-truth, derived from readonly
  gound_truth/run-55580608: scalars/budget/probes exact, shell original tolerance.
  Previously user-accepted V100/JUPITER differences remain; no reference or
  tolerance was modified, and no new byte-exact historical-platform pass claimed.
- N512 production configuration: Alvelius,CFL0.5,statistics/spectra/budget/
  correlations5,probes1,rolling full checkpoint1000,snapshot5000,final checkpoint
  enabled. Prepared900 steps from immutable step120000 snapshot; identical200
  additional-step controls/profile from120900 to121100, including checkpoint
  121000. Complete restart state/forcing metadata and probes h5diff exact;
  scalar/budget CSV exact. Full-capture maximum shell error1.7348e-18,
  directional-spectrum4.441e-16, correlation8.882e-16; existing tolerances pass
  (shell rtol1e-12/atol1e-14, directional rtol2e-11/atol2e-12). No CUDA/MPI/HDF5/
  configuration errors after the injection conflict was removed.
- Follow-up job2934783 independently PASSED N32 before N512 with CUDA+NVTX only,
  removing OS-runtime tracing. Same production/control data and placement.
  Max per-rank mean RK timestep,190 post-warmup samples: control38.2376697ms
  (rank1),adapter38.2666591ms (rank2),full145.312869ms (rank2),focused143.256225ms
  (rank2). Adapter overhead0.0758%; total profiler overhead280.03%/274.65%.
  Single matched samples quantify perturbation, not a repeated benchmark.
- Generated shared-clock native Nsight report (1,117,408,768 bytes), standalone
  interactive HTML, overview/normal-step/checkpoint PNG+SVG and numeric metrics.
  Validated4 GPU device IDs,8 rank markers,800 CFL markers,161956 GPU kernels
  and272848 PMPI ranges in the full trace. Derived steady window completed
  120910..121090 excludes startup/warmup and final10 steps/final checkpoint.
  Viewed the figures and checked HTML JavaScript syntax with Electron/Node.
- Full-capture GPU no-recorded-kernel/copy/memset gaps72.7..74.1%;97..98% of
  those gaps overlap recorded PMPI intervals, longest35.7..45.5ms. CPU file I/O
  visibly overlaps continuing GPU activity at checkpoint121000. Marker intervals
  average167.15ms for diagnostics steps versus140.15ms otherwise. All are
  perturbed-capture observations, not production idle or avoidable wait estimates.
  cuEventQuery recorded40,163,763 calls; tracing polling is a likely contributor
  to overhead/report size (inference; no causal breakdown measured).
- Limits: no hardware SM-utilization counters or CPU scheduling/sample trace;
  communication DMA can be unrecorded. Untraced CPU gaps are not idle. Derived
  CUDA/OS CPU calls below10us omitted; native report retains CUDA calls. MPI,
  CUDA and OS intervals may nest/overlap and are not additive. Root max timings
  include responsible compute rank rather than rank-zero-local time only.
- Accounting: failed trial91s,smoke86s,production570s,focused478s;288 billed
  CPUs each,total1225 node-seconds=20m25s=98.0 core-hours. About29s for200
  profiled simulation steps versus7.7s ordinarily; export/trace conversion
  dominates allocated wall time. Queue/setup/local analysis are additional.
- Evidence archive includes exact helper/scripts/configs/build caches/logs,
  timing CSVs, validation summaries and affinity/profiler environment. Native
  report local; multi-GB SQLite exports retained on JUPITER. No cleanup of
  ground truth, production snapshots or user files performed.


<a id="alvelius-180k-plots-20261116"></a>

## Plot the complete180000-step Alvelius run (2026-11-16)

- Post-processing only; no solver changes, builds, submissions, commits or push.
  Confirmed continuation2934493 COMPLETED0 at step180000,time27.047430114384042.
  Combined jobs2885567,2886176,2934493 from the original JUPITER run roots;
  each contributes60000 steps. Source commit4b31d10 for all three segments.
- Saved a new statistics-and-plots/jupiter-alvelius-180000-whole-run-20261116
  folder, preserving the earlier120000-step plots. Original simulation CSV/HDF5
  files remain unchanged. Exact configs, source/config hashes and three original
  timing CSVs retained with plotting inputs. Streaming extraction script saved
  locally and under hit-alvelius-180000-20261116 on JUPITER.
- Verified36000 scalar/budget samples with counters0..179995 every5,180000
  probe samples0..179999 with identical positions, strictly increasing clocks,
  exact agreement of flow/budget/probe sample times, monotonic accumulated
  turnovers and cumulative input across both restarts. Both segment boundaries
  marked at t=9.14512179,18.0335004164.
- Streamed every large spectrum/spatial-correlation sample; retain selected
  profiles at steps0,30000,60000,90000,120000,150000,179995 plus physical-time
  weighted full/latter-half means. Latter half t=13.5239208604..
  27.0467030552. Mean spatial rho uses mean covariance/mean
  zero-lag covariance; spectral zero-lag closure passes existing tolerances.
- Recomputed temporal autocorrelations from all180000 samples at256 fixed
  Eulerian probes. Uniform physical-time interpolation, individual temporal
  means removed, pooled unbiased covariance normalized by pooled variance;
  full/latter-half windows and quarter-window maximum lags. Startup is included
  in the full-run curve; no stationarity/convergence conclusion implied.
- Generated12-page PDF,12 PNG/SVG panels,25 individual scalar PNGs, joined
  scalar/budget CSVs, compact inputs, metadata and ZIP. Background major/minor
  grids preserved. Viewed overview, temporal correlations and timing figure;
  checked12 PDF page objects, ZIP CRC and input/normalization assertions.
- Timing figure includes all three segments; explicitly notes that segment3
  enables GPU-event timing while segments1/2 do not. Nested/overlapping rank
  maxima are not additive or an identical-instrumentation speed benchmark.
- Last scalar sample t=27.046703055209946 at179995 follows
  the existing pre-step cadence; no synthetic final180000 sample added.


<a id="alvelius-stationarity-analysis-20261116"></a>

## Assess180k stationarity and component-spectrum separation (2026-11-16)

- Post-processing only; no solver, production configuration, job submission,
  commit or push. Preserved existing analysis and used a separate
  analysis/review-20261116 subfolder in the180000-step plotting directory.
- Recomputed physical-time scalar windows and streamed all36000 shell spectra
  on JUPITER into independent3-time-unit/aggregate windows. Piecewise-linear
  integration includes interpolated window boundaries. Recomputed latter-half
  spectra agree with earlier plotting inputs within1.11e-16 absolute error.
- Post6 mean dissipation1.001475 versus input approximately1; post9 meanK3.06734.
  Windows9..18 versus18..27.0467: K3.09326->3.04156,epsilon1.02594->0.990944,
  L1.16521->1.18373,Re_lambda192.868->193.005. Bounded reversals are consistent
  with approximate statistical stationarity; strict stationarity/convergence
  not established. Global-K first-zero correlation integral1.1476 gives roughly8
  effective realizations after9, a descriptive finite-window estimate only.
- Latter-half component-variance ratios[0.95006,1.01043,1.03951]; largest scales
  retain finite-time anisotropy. Shells1..3 carry66.5% energy. Band departures
  <=0.216% for10..30,<=0.101% for31..100,<=0.515% for101..200; nine gradient
  second moments within0.615% of isotropic proportions. No full isotropy claim.
- Confirmed high-k u/w separation: k200[0.99016,1.00077,1.00906]; k241
  [0.97506,1.00029,1.02464]. Above100 contains0.027804% energy. Cutoff point
  included in plotted limits; no clipping of its roughly2.5% departures.
- For101..200, u/w ratios change0.99143/1.00915 at21..24 to0.99954/1.00345
  at24..27. Broader later windows retain a small offset, but no monotonic
  temporal divergence follows. Sampling/physical/numerical origins unresolved;
  longer/independent-seed/resolution tests are proposals, not completed validation.
- Saved fresh scripts, weights, band-ratio CSV, metrics JSON,2-pagePDF and two
  PNG/SVG diagnostics. Viewed figures, checked PDF page count and spectral
  agreement. Referenced Oliver et al., arXiv1311.0828 for correlated DNS sampling
  uncertainty; raw counts are not treated as independent samples.


<a id="spectral-cutoff-analysis-20261116"></a>

## Inspect the spectral cutoff and component-spectrum overlap (2026-11-16)

- Read-only analysis at production source4b31d10; no solver changes, builds,
  submissions, commit or push. Saved analysis/cutoff-review-20261116 beneath
  the180k plotting directory, with metrics, assessment and four-panel PNG/PDF.
- Confirmed a real absolute-energy upturn: E230=1.3486e-7,E241=3.3185e-7.
  Nominal cutoff sqrt(2)*512/3=241.359; all shells242+ are zero. Source filter
  compares floor(|k|+0.5), retaining radii up to241.4995,0.058% beyond nominal.
  Filter rounding is a candidate to test, not a demonstrated causal explanation.
- Post6 kmax_eta1.9279..2.0765 supports conventional low-order resolution
  expectations but does not establish grid convergence or trustworthy extreme
  gradient/PDF tails. Last230..241 shells carry0.0000721% energy; shell-centre
  k^2 weighting estimates0.0412% mean-dissipation contribution. Exact per-mode
  dissipation not computed. Referenced Yeung et al.2018,PRF3,064603.
- Integrated component energies[0.9637877162,1.0250338785,1.0545252750]; w/u
  energy ratio1.0941468. Verified spectral sums against half of physical-time
  mean component variances with rtol1e-12/atol1e-14. Low-k differences dominate
  the integral; log-log display compresses relative differences. New linear
  low-k panel illustrates overlap versus unequal integrated energy.
- Noted refinement parameter coupling: inverse viscosity scales as
  (NSS/RES)^(4/3)*energy_in^(-1/3). At fixed power,512/RES2 versus1024/RES4
  preserves viscosity;1024/RES2 does not isolate grid resolution. Controlled
  cutoff/timestep/grid comparisons remain proposals, not completed validation.
- Viewed generated figure, including true cutoff position and last positive
  shell. Original source/output/ground-truth files preserved.


<a id="energy-window-plots-20261116"></a>

## Plot total/component energies in2-time-unit windows (2026-11-16)

- Post-processing only; no solver changes, builds, submissions, commits or push.
  New folder statistics-and-plots/jupiter-alvelius-180000-2time-windows-20261116
  preserves all earlier plots and original simulation outputs.
- Used all36000 shell-spectrum samples from JUPITER jobs2885567,2886176,
  2934493. Streamed original CSVs into13 exact, non-overlapping2-unit windows
  from0..26, plus a clearly labelled final2-unit window25.0467030552..
  27.0467030552 overlapping the preceding window to include the recorded end.
- Used physical-time trapezoidal integration with interpolated boundaries;
  validated every duration/weight sum=2. Scalar means and component variances
  independently match summed spectra: maximum absolute discrepancy4.885e-15;
  total spectrum equals sum of components within rtol1e-12/atol1e-14.
- Generated18-page PDF,4 overview/facet panels,14 individual two-panel interval
  figures, PNG/SVG, numeric energy CSV, metadata and ZIP. Complete/logarithmic
  spectra and low-k/linear spectra shown with common scales; horizontal bars
  denote averaging spans, not uncertainty. Time-coloured curves show evolution.
- Viewed integrated-energy, spectral-evolution and low-k facet figures; verified
  18 PDF page objects and ZIP CRC. Reproduction scripts, exact input weights,
  reduced spectra, full scalar plotting input and source run metadata retained.
  No new numerical solver validation was needed for this read-only plotting task.


<a id="velocity-pdf-sampling-study-20261116"></a>

## Recommend one-point PDF sampling from the180k run (2026-11-16)

- Analysis only; no solver source/config changes, feature integration, commit or
  push. New statistics-and-plots/jupiter-alvelius-pdf-design-20261116 folder.
  PDF implementation remains absent from dev; recommendations are proposed.
- Recorded extrema across the run[-10.165534,+8.919479]; post9 component RMS
  [1.39621,1.43922,1.45393]. Recommend common fixed raw-velocity bounds[-12,12],
  256bins,width0.09375. Existing[-10,10] bounds would clip observed velocities.
  Require underflow/overflow/nonfinite counts rather than silent clipping.
- CPU-only postprocessing2939737 COMPLETED0 on JUPITER,87s/288 billed CPUs,
  6.96 core-hours. Full512^3 Fourier checkpoints90000,120000,150000,180000
  transformed with scipy.irfftn(workers=8); normalization verified by Parseval
  for all12 component fields and scalar variances for9 matching output cases.
  No simulation restart or GPU histogram performance test was performed.
- Compared uniform-jitter stratified point sets of256,512,4096,32768,262144,
  1048576 against each full-grid population,8 placements per field/component.
  Recommended64^3=262144 GLOBAL points (65536/GPU with current4-GPU placement):
  maxCDF difference0.13335 percentage points,maxvariance relative error0.20943%.
  32768points:0.5604pp/1.3353%;1048576points:0.07218pp/0.08291%. These are
  finite conditional sampling comparisons, not true-ensemble confidence bounds.
- Compared piecewise-uniform histogram representations with4096-bin full-grid
  CDF values. MaxCDF error128bins0.08210pp,256bins0.02065pp,512bins0.00558pp.
  256 representation error is below observed default spatial/cadence errors.
- Probe-based thinning after9,121068 frames/256 fixed positions,4 offsets per
  candidate interval25..5000 steps, physical-time weighting, no per-probe mean
  subtraction. Initial250-step candidate pooledCDF difference0.08808pp;
  further eight2-unit-window checks raised its maximum to0.37798pp.
  Final recommendation100steps(~0.01493 physical time):pooledCDF0.04064pp,
  short-window0.13319pp; short-window second-moment relative error<=0.08099%.
  Cadence tests are against the same probes at full cadence, not full-grid
  time-resolved truth. Re-evaluate step cadence when grid/CFL changes.
- Tail limitation: one component snapshot has only13 full-grid points beyond
  4 instantaneous RMS; default subset expects0.025 such points. Recommend a
  full-grid mode for detailed far tails plus longer averaging/tail-count checks.
  No rare-tail convergence or statistical independence claim; even1M can miss
  such features. SmallCDF error does not bound relative PDF tail-bin error.
- Recommend uniform spatial coverage, separate reproducible sampling RNG,
  optional subset refresh, preserve fixed256 probes for correlation/homogeneity;
  save per-sample counts/edges/times,64-bit counts and actual sample counts.
  Temporal averaging remains postprocessing with physical-time weights. These
  designs are proposals, not implemented runtime behavior or measured speedups.
- Saved scripts, raw JSON, window tests, CSV summaries, allocation/logs and
  comparison PNG/PDF/ZIP; viewed figure, verified PDF page count/ZIP CRC.
  Original solver/checkpoints/statistics/ground-truth files unchanged.
