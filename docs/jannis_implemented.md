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

- Primary median: **1.90099768 s/step**; repeat range **1.90063100ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Â ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã¢â‚¬Â¦Ãƒâ€šÃ‚Â¡ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã…Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™Ãƒâ€ Ã¢â‚¬â„¢ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã†â€™Ãƒâ€šÃ‚Â¢ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã‚Â¡ÃƒÆ’Ã¢â‚¬Å¡Ãƒâ€šÃ‚Â¬ÃƒÆ’Ã†â€™ÃƒÂ¢Ã¢â€šÂ¬Ã‚Â¦ÃƒÆ’Ã‚Â¢ÃƒÂ¢Ã¢â‚¬Å¡Ã‚Â¬Ãƒâ€¦Ã¢â‚¬Å“1.90293294**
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
