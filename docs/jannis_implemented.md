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

- Primary median: **1.90099768 s/step**; repeat range **1.90063100ÃƒÂ¢Ã¢â€šÂ¬Ã¢â‚¬Å“1.90293294**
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
