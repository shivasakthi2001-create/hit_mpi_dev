# Implementation report since the ground-truth commit

Last updated: 31 October 2026
Branch: `dev`
Ground-truth baseline: `f51e9b3` (`main-with-stats`)
Current committed HEAD: `0368c6a`
Committed change size: 37 files, 3,829 additions, 361 deletions

## Executive summary

Since the ground-truth commit, the solver has been changed from a program that
mainly writes loosely arranged output files into one that can run in reproducible
segments, restart from complete HDF5 state, use combined or reduced velocity
storage, and report detailed solver/MPI/I/O timings. Solver MPI traffic has also
been moved onto an isolated communicator in preparation for dedicated I/O ranks.

The latest committed step lets compute ranks hand checkpoints to dedicated MPI
writer ranks so computation may overlap HDF5 output.

The most important findings are:

- Full checkpoints can be restarted without changing the result: the regression
  requires bit-for-bit equality between continuous and split runs.
- One combined HDF5 file is equivalent to the legacy three-file input and is much
  easier to archive and restart from.
- Reconstructing one velocity component is useful, but only after the field has
  passed through the solver's projection/dealiasing path.
- Removing raw `u` directly was not valid: it changed the velocity L2 norm by
  62.7% after startup projection and removed about half of the energy.
- The projected reduced format saves about one third of velocity-file storage,
  but introduces small floating-point reconstruction error and is not suitable
  as bitwise ground truth.
- Performance measurements must separate FFT, MPI, RK work, diagnostics, and I/O;
  a single total runtime cannot identify which optimization helped.
- Separating solver communication from `MPI_COMM_WORLD` is necessary before
  safely assigning distinct compute and I/O roles.
- Asynchronous checkpointing has a bounded design (one checkpoint in flight).
  N=32 equality and timing validation passes on Lichtenberg. The first 50 N=512
  scalar samples also remain byte-identical to the stored ground truth; controlled
  production-size performance measurements remain pending.

## Baseline at `f51e9b3`

The ground-truth commit already contained the statistics-branch work: scalar flow
statistics, energy spectra and budgets, velocity extrema, fixed probes, run-limit
validation, and comparison tooling. This report does not claim those features as
new. They remain important because the new I/O, restart, and MPI changes must not
alter their numerical results.

## 1. Structured and reproducible output

Commit: `9b6a858` — `Add structured simulation output layout`

### What changed

- Added `application.output.root` as the optional root of all generated results.
- Added reusable output-path resolution and parent-directory creation.
- Grouped raw checkpoints, final fields, probes, statistics, restart state, and
  later timing output by purpose.
- Kept all input paths outside the output-root rewriting logic.
- Kept absolute paths unchanged.
- Kept old configurations working when `output.root` is absent.
- Accepted `snapshots` as a compatibility alias for the new `checkpoints` group.
- Reserved `cfg`, `logs`, and `plots` for launch and post-processing tools.
- Added `docs/OUTPUT_LAYOUT.md` and updated the example `run.conf`.

### Findings

- A single case root makes a simulation segment archivable and removable without
  searching the working directory for related files.
- Input and output path handling must remain separate. Re-rooting initial
  conditions would silently make configurations depend on the result directory.
- Only directories needed by enabled outputs should be created. Empty directory
  trees make it harder to tell which features actually ran.
- A continuation should use a fresh segment/output root. Some diagnostics append,
  whereas spectrum and budget outputs intentionally reject an existing path.
- Directory layout alone is not complete provenance. The config, Slurm script,
  executable hash, Git revision, and checksums still need a run manifest.

## 2. Complete restart checkpoints

Commit: `6bef129` — `Add restartable simulation checkpoints`

### What changed

- Added checkpoints containing Fourier-space `u`, `v`, and `w`, simulation time,
  viscosity, and the completed RK step number.
- Added configurable checkpoint cadence and optional final checkpoint creation.
- Added `application.restart.from` to resume a later job from a complete file.
- Added checkpoint metadata validation before continuation.
- Wrote checkpoints to `*.tmp` and renamed them only after HDF5 closed.
- Kept `restart/timeCounter.out` as a small status record, not restart state.
- Added N=32 restart regression automation and a two-GPU Slurm workflow.

### Findings

- A full checkpoint is sufficient to continue the solver exactly. The regression
  compares a continuous four-step run with a two-step run restarted for two more
  steps and requires identical final HDF5 contents.
- A timestep counter alone is insufficient. Exact continuation also requires all
  spectral velocity state plus time and compatible physical parameters.
- Publishing by rename prevents an interrupted HDF5 write from looking like a
  valid recovery point. A remaining `.tmp` file must never be selected to restart.
- Work performed after the most recent completed checkpoint is intentionally
  repeated after a scheduler interruption.
- Restart metadata must be checked. Continuing with a different viscosity or
  invalid step/time would produce a plausible-looking but physically inconsistent
  trajectory.

## 3. Combined HDF5 velocity storage

Commit: `c439274` — `Combine velocity fields in HDF5 files`

### What changed

- Made one HDF5 file with `u`, `v`, and `w` datasets the preferred velocity format.
- Stored `time`, `nu`, and `n_file` metadata in checkpoint/final files.
- Added combined-file initial-condition reads and final-field writes.
- Kept legacy `read.U/V/W` and `write.U/V/W` support as a fallback.
- Updated the ISO512 initial-condition reference to the combined representation.

### Findings

- The N=32 regression requires combined input and legacy three-file input created
  from the same state to produce identical final velocity output.
- A single file reduces configuration mistakes where components from different
  times or cases are accidentally mixed.
- One file is easier to move, checksum, document, and supply as `restart.from`.
- Backward compatibility is useful during migration, but new runs should use the
  combined schema so there is one authoritative state object.

## 4. Projected reduced velocity representation

Commit: `2a44bdf` — `Add projected reduced initial conditions`

### What changed

- Added an opt-in format storing full `v` and `w` plus the `u_kx0` plane.
- Reconstructed other `u` modes from incompressibility:

  ```text
  u = -(ky*v + kz*w) / kx, for kx != 0
  ```

- Stored the `kx = 0` plane explicitly because the formula cannot divide by zero.
- Added automatic reduced-file detection for initial fields and checkpoints.
- Added reduced checkpoint and final-output configuration.
- Added `ISO512.00.000.projected-reduced.h5` through Git LFS.

### Findings

- Deleting `u` from the original raw ISO512 field is not valid. After startup
  projection it changed the velocity L2 norm by 62.7% and removed approximately
  half of the kinetic energy.
- The field must first pass through the solver's ordinary dealiasing and Fourier
  projection. A zero-timestep solver run was used to generate the projected
  reduced input.
- The reduced representation is approximately 1.079 GB at 512 cubed, compared
  with about 1.617 GB for the full three-component representation: roughly a
  one-third reduction.
- The regression requires reduced files to be less than 80% of full-file size.
- Reduced initial and restarted results are compared with an absolute HDF5
  tolerance of `1e-6`. This confirms close agreement, not bitwise equality.
- Full files remain mandatory for authoritative restart, ground truth, and exact
  regression comparisons. Reduced files are appropriate for warm restart/archive
  cases where the small reconstruction error is acceptable.
- This reduces persistent storage and I/O volume; it does not by itself reduce
  the solver's full in-memory velocity representation during timestepping.

## 5. Detailed performance instrumentation

Commit: `54b108e` — `Add optional solver performance timings`

### What changed

- Added compile-time option `HIT_ENABLE_TIMING` for low-overhead host timing.
- Added `HIT_ENABLE_GPU_TIMING` for optional CUDA-event measurements.
- Excluded ten warm-up steps before starting the recorded timing window.
- Added timing regions for:

  - total run and RK step;
  - forcing/dealiasing;
  - diagnostics;
  - nonlinear RHS;
  - RK updates and projection;
  - FFT work;
  - MPI collectives, point-to-point calls, and waits;
  - checkpoint and final-field I/O;
  - optional GPU stream work.

- Aggregated rank-level minimum, average, maximum, call count, and transferred
  bytes into `performance/timings.csv`.

### Findings

- The first steps are initialization/warm-up outliers and should not be mixed with
  steady-state performance results.
- MPI call time and MPI wait time need separate reporting. High wait time can
  indicate load imbalance or insufficient overlap even if transfer time is small.
- Checkpoint and final output must be measured separately from the RK loop;
  otherwise storage performance can be mistaken for solver performance.
- CUDA-event timing can synchronize device work and perturb the measurement, so
  it is optional and should not be enabled unknowingly in production benchmarks.
- Instrumentation is now available, but the repository does not yet contain a
  controlled JUPITER/Lichtenberg timing comparison or scaling report. No speedup
  should be claimed from this commit alone.

## 6. Solver-owned MPI communicator

Commit: `bdd19a3` — `Route solver MPI through compute communicator`

Scope: 15 files changed, 128 additions, 102 deletions.

### What changed

- Added a solver-owned `COMPUTE_COMM`, initially duplicated from
  `MPI_COMM_WORLD`.
- Routed FFT exchange, statistics reductions, probes, random shifts, HDF5 I/O,
  timing aggregation, setup barriers, and RK coordination through it.
- Kept `MPI_COMM_WORLD` for fatal process-wide aborts.
- Added communicator initialization/finalization to the solver and integration
  test.

### Findings

- Using a separate communicator gives solver messages their own communication
  context. Identical integer tags used by another library cannot accidentally
  match solver traffic.
- This refactor is numerically intended to be neutral; it changes communication
  context rather than data decomposition or formulas.
- It provides the required boundary for the current compute-rank/I/O-rank split.
  Without it, non-compute ranks would incorrectly enter solver collectives.
- A temporary two-rank N=32 job was prepared to compare step-2 and step-4
  checkpoints with `h5diff`. Neither that temporary job file nor its result log is
  tracked, so the exact run cannot be independently audited from the checkout.

## 7. Asynchronous dedicated checkpoint writers

Commit: `6440159` — `Add dedicated checkpoint post ranks`

Scope: 8 files changed, 750 additions, 22 deletions.

Status: committed; N=32 synchronous/asynchronous scalar and HDF5 equality passed
in Lichtenberg job `55815394`. The scheduler log remains in cluster scratch and
the required N=512 regression is still pending.

### What changed

- Added `HIT_IO_RANKS` to divide world ranks into compute and I/O roles.
- Compute ranks use `COMPUTE_COMM`; writer ranks use `IO_COMM` and never
  initialize CUDA or enter `starSimulation()`.
- Added a writer service that receives checkpoint commands and field data.
- Added one pinned-host snapshot allocation per compute rank.
- Added bounded 64 MiB MPI chunks for large field transfers.
- Added nonblocking sends and writer acknowledgements.
- Limited the queue to one checkpoint in flight; the next submission waits before
  reusing the pinned buffer.
- Preserved full and reduced HDF5 schemas, metadata, and `.tmp` publication.
- Supported two layouts:

  1. One shared serial writer for all compute ranks.
  2. A positive multiple of writers per compute rank using parallel HDF5 and
     x-slab hyperslabs.

- Preserved synchronous checkpoint behavior when `HIT_IO_RANKS` is unset or zero.
- Kept final result writing synchronous for this first implementation.

### Preliminary design findings

- Bounded depth prevents unbounded memory growth if the filesystem is slower than
  the checkpoint cadence.
- The writer needs only a component-sized receive buffer, but each compute rank
  currently pins a complete local three-component snapshot. This is a deliberate
  memory-for-overlap tradeoff that must be measured at target grid sizes.
- The device-to-host snapshot copies are currently synchronous. Disk writing can
  overlap later computation, but snapshot creation itself is not yet overlapped.
- If the next checkpoint becomes due before the previous write completes, the
  compute ranks wait. The useful cadence therefore depends on measured writer
  throughput.
- Multiple paired writers require a parallel HDF5 build and correct rank
  placement. More MPI ranks do not automatically mean more I/O throughput.
- A fair benchmark must compare identical checkpoints and report solver time,
  checkpoint submission time, writer duration, wait time, and total wall time.
- Until HDF5 equality and restart equivalence pass for serial and parallel writer
  modes, this work must not replace the synchronous production path.

## 8. Split FFT and checkpoint timing regions

Commit: `4edb549` — `Split solver and checkpoint timing regions`

Scope: 8 files changed, 332 additions, 42 deletions.

### What changed

- Added individual counters for local FFT execution, transpose kernels, D2H,
  FFT MPI, H2D, checkpoint capture, checkpoint network transfer, and checkpoint
  disk activity while retaining the existing aggregate regions.
- Kept diagnostics as a distinct region covering statistics, spectra, budgets,
  probes, and their required copies and reductions.
- Replaced per-operation CUDA synchronization with queued CUDA events. Completed
  intervals are harvested later, so reading a timer does not serialize every FFT
  stage.
- Kept host-transfer counters at zero for GPU-direct MPI paths where those copies
  do not occur.
- Returned writer-rank receive and disk durations to compute ranks before the
  final timing reduction, including the final outstanding asynchronous
  checkpoint.
- Added `max_rank` and `max_call_ms` to the timing CSV. The writer still creates
  one CSV, but values are reduced over `COMPUTE_COMM` rather than representing
  rank zero alone.
- Preserved timing-disabled compilation: GPU wrappers and MPI detail scopes
  compile to no-ops when their timing switches are disabled.

### Lichtenberg validation

Lichtenberg job `55815394` completed successfully on one node with two H100 GPUs.
The N=32 case ran for 20 steps; the first 10 steps remained the timing warm-up.
The job built timing-disabled, CPU-timing, GPU-timing, and GPU-direct
(`PIPE_XFER` plus `USE_GPU_MPI`) executables. It then ran:

- two compute ranks with host-staged transfers;
- two compute ranks with GPU-direct transfers; and
- two compute plus two paired checkpoint-writer ranks.

The scalar statistics were byte-identical between CPU-timed, GPU-timed,
GPU-direct, and asynchronous-writer runs. `h5diff` reported no difference between
the synchronous and asynchronous step-20 checkpoints. GPU-direct timing reported
zero D2H and H2D calls as intended.

Selected maximum accumulated times over the measured post-warm-up window were:

| Region | Host-staged | GPU-direct |
|---|---:|---:|
| Local FFT | 4.249 ms | 4.131 ms |
| Transpose kernels | 4.130 ms | 4.048 ms |
| D2H | 1.826 ms | 0 |
| FFT MPI | 2.611 ms | 3.132 ms |
| H2D | 2.165 ms | 0 |

For the asynchronous checkpoint, capture took at most 0.049 ms, writer receive
time 0.025 ms, and disk work 1.956 ms. These are N=32 functional measurements,
not representative production performance numbers. The N=512 first-50-step
comparison against `gound_truth/run-55580608` was still pending for this commit;
section 9 records the later completed correctness run. No N=512 performance
conclusion is claimed here.

## 9. Move selectable build variants into `run.conf`

Working change: `Move solver variants into run configuration` (not yet
committed).

### What changed

- Replaced the `PIPE_XFER`, `USE_GPU_MPI`, `USE_NB_COMM`, and `USE_TOGETHER`
  build variants with documented `application.communication` settings. One
  executable can now select the collective baseline or pipelined host-staged and
  GPU-direct blocking/nonblocking exchanges.
- Added `batch_peers` for bounded groups of pipelined peer exchanges. Pipelined
  XOR exchange now rejects non-power-of-two compute-rank counts explicitly.
- Moved host timing, CUDA-event timing, the timing warm-up, and NVTX selection
  into `application.performance`. CMake reads the same config and compiles out
  disabled instrumentation, while startup rejects a runtime config that does
  not match those compiled features.
- Added CUDA Toolkit compatibility for NVTX 3 and the legacy NVTX target.
- Removed the old `PIPE_XFER`, `MIN_KB_XFER`, and `TOGETHER` environment-variable
  controls. They could not describe all compiled variants and made run
  provenance ambiguous.
- Added comments beside every new setting in `run.conf`, including data paths,
  constraints, reconfiguration requirements, and intended production defaults.
- Left implementation macros, include guards, HDF5 capability detection, and
  fixed CUDA kernel tuning constants internal. They are not user-selectable
  solver variants. `NSS` and `RES` were already derived from `run.conf`.

### Design decisions

- `pipeline=false`, `transfer="host_staged"`, `exchange="sendrecv"`, and
  `batch_peers=1` preserve the ordinary host-staged `MPI_Alltoall` baseline.
- Communication choices are runtime selections because they do not change data
  layout or compiled kernels. Timing and NVTX remain compile-time translations
  of config values so disabled instrumentation retains no per-step overhead.
- GPU-direct mode requires CUDA-aware MPI and is allowed only with the pipelined
  exchange. The config names the requirement rather than hiding it in a build
  command.

### Lichtenberg validation

- Job `55819413` ran N=32 for 20 steps with two ranks on one H100. Collective,
  pipelined host blocking, host nonblocking, GPU-direct blocking, GPU-direct
  nonblocking, and timing-disabled cases produced byte-identical scalar CSVs.
  `h5diff` found no difference in their step-20 checkpoints, and the
  timing-disabled case produced no timing CSV.
- The same smoke workflow compiled timing-enabled, CUDA-event-timed,
  timing-disabled, and NVTX-enabled configurations successfully.
- Job `55819448` used four ranks on one H100 so `batch_peers=2` covered multiple
  remote peers. Host-staged and GPU-direct nonblocking cases again matched the
  collective scalar CSV and checkpoint exactly.
- Job `55819434` used two A100 GPUs with one compute rank per GPU for N=512. It
  used the original three-component ISO512 input, the baseline diagnostics
  cadence, and stopped after 50 steps. Its header plus 50 scalar samples were
  byte-identical to the corresponding lines in
  `gound_truth/run-55580608/output/statistics_small.dat`; therefore every one of
  the 26 pointwise scalar columns had zero observed difference.

These tests establish correctness of the configuration migration and supported
communication paths. They do not establish which path is fastest at production
scale; that requires controlled timing runs with identical hardware placement.

## 10. Default to GPU-direct MPI and one host checkpoint writer

Commit subject: `Default to GPU-direct MPI and one host checkpoint writer`

### What changed

- Use pipelined CUDA-aware MPI with nonblocking FFT exchanges and one peer
  per batch in the checked-in case. The Slurm templates request one additional
  MPI task and default `HIT_IO_RANKS` to 1. That task writes each restart file
  through serial HDF5 on the host. The JUPITER launcher binds compute ranks and
  the writer to separate cores and uses host-only UCX transports for the writer.
- Both launchers accept `HIT_IO_RANKS=0` with a matching task count for
  synchronous checkpoints. Direct launches continue to select their MPI roles
  through the environment. An MPI build without CUDA support can use the
  host-staged exchange in `run.conf`.

### JUPITER benchmark

- Selection evidence from unmodified `7da1c86` on JUPITER, N=512 on four GH200s,
  job `2839058`: three 50-step repeats with checkpoints at 20, 40, and 50.
  Median RK step was 443.6 ms with host staging and 33.6 ms with GPU-direct and
  one writer. The median compute-communicator maximum in checkpoint calls was
  1.553 s with synchronous GPU-direct and 0.070 s with one writer. One writer
  had the lowest median Slurm step wall time (11.78 s versus 13.42 s with four).
  Median checkpoint completion was 0.388 s with one writer and 0.100 s with
  four. This is a single-node result.

### Validation

- Revalidation on 2026-11-11 from `7da1c86` with the new `run.conf` and launcher.
  Evidence is in `/e/scratch/training2659/hollmann1/runs/hit-defaults.K228PLCx`
  on JUPITER. Set `PREVIOUS_RUN` to the sibling `hit-hdf5-7da1c86.uHE554yJ`
  benchmark directory, then run `bash -l build-defaults.sh 32` and
  `sbatch --reservation= --parsable verify-defaults.slurm 32 | tee smoke.job`.
  After completion and `32.PASSED`, `bash -l advance-defaults.sh` builds and
  submits N=512. The harness invokes the checked-in launcher inside a matching
  five-task allocation. The control uses four tasks and the previous
  host-staged case.
- Release builds use CUDA architecture 90, `HDF5_PREFER_PARALLEL=TRUE`, host
  timing enabled with 10 warmup steps, GPU-event timing and NVTX disabled.
  Modules: Stages/2025, GCC/13.3.0, OpenMPI/5.0.5, CUDA/12, HDF5/1.14.5,
  CMake/3.29.3. On `jpbo-062-15`, ranks 0–3 used one GH200 each on CPU cores
  0/72/144/216. Rank 4 used CPU core 1 with GPUs hidden. Both runs used RES=2,
  negative damping and CFL=0.5. Lichtenberg launcher syntax and task counts
  were checked with a stub MPI launch in WSL.
- N=32 smoke job `2839455` completed before N=512 job `2839478`. Smoke used
  24 steps with checkpoints every 12. N=512 used the configured 100-step
  cadence, stopped after 50 steps, and wrote the final full checkpoint. Both
  jobs matched the host-staged control exactly for full checkpoint datasets,
  final fields, probes, scalar statistics and budgets. Maximum spectrum
  differences were 1.388e-17 and 4.337e-19, respectively, with rtol=1e-12,
  atol=1e-14. The N=32 restart from step 12 and N=512 25+25 restart reproduced
  the continuous final state exactly. At N=512 the combined restarted probes,
  scalar statistics and budgets also matched exactly. Restart spectra differed
  by at most 8.674e-19 under the same tolerance.
- In the fresh N=512 run, the communicator maximum RK time was 33.742 ms/step
  on rank 3 versus 441.367 ms/step on rank 2 for the control. Maximum compute
  checkpoint call time was 30.409 ms on rank 2 versus 504.340 ms on rank 3.
  The one host writer acknowledged completion after 0.419 s.
- Compared the first 50 steps with read-only `gound_truth/run-55580608`.
  The configured reduced-input/direct-start case differs from the stored
  full-input/legacy-start case, as does the host-staged control. Peak absolute
  TKE difference was 0.10750905. A separate legacy-input/start run matched
  scalar statistics and spectra within rtol=1e-12, atol=1e-14, and matched
  probe velocities, times, steps, dt and phase shifts exactly. Probe positions
  differ at rounding scale and budget derivative/residual differences reached
  2.786e-12, exceeding the comparison tolerance. Job `2839058` reproduced
  these historical differences before the defaults changed. Strict historical
  validation remains open. Stored final fields are outside the first-50-step
  window.

## Validation inventory and evidence level

| Area | Validation mechanism | Expected/recorded finding | Evidence status |
|---|---|---|---|
| Full restart | Continuous 4 steps vs. 2 + restart + 2 | Step-4 checkpoint and final field must be bit-for-bit equal | Regression implemented |
| Combined input | Combined file vs. legacy U/V/W from same seed | Final fields must be identical | Regression implemented |
| Reduced initial state | Full projected state vs. reduced reconstruction | Difference accepted only within `1e-6` | Regression implemented; format finding documented |
| Reduced restart | Full continuation vs. reduced warm restart | Difference accepted only within `1e-6`; file below 80% size | Regression implemented |
| Checkpoint publication | Search output after successful run | No `.tmp` file may remain | Regression implemented |
| Run controls | Invalid/missing/type-mismatched config cases | Reject before GPU setup or output creation | Regression implemented |
| CFL behavior | CFL 0.25, 0.5, and 1.0; one/two ranks | First timestep scales proportionally | Regression implemented |
| End-time behavior | Time limit between normal steps | Last step clips exactly to requested end time | Regression implemented |
| Longer small run | 500-step N=32 case | Correct count, finite positive dt, consistent CSV/counter | Regression implemented |
| Statistics/probes | Analytic CUDA tests and integration test | Correct reductions/interpolation; solver arrays unchanged | Inherited tests |
| Compute communicator | Two-rank reference checkpoint `h5diff` | No numerical change expected | Temporary job prepared; files/log not retained |
| Asynchronous writer | N=32 with two compute + two paired writers | Scalar statistics identical; step-20 checkpoint matches synchronous output with `h5diff` | Passed in Lichtenberg job `55815394` |
| Performance instrumentation | N=32 host-staged and GPU-direct timing runs | Separate FFT/copy/MPI regions; GPU-direct D2H/H2D remain zero; maximum rank reported | Passed in Lichtenberg job `55815394` |
| N=512 ground-truth regression | First 50 steps against `gound_truth/run-55580608` | Header and all 50 scalar rows are byte-identical across all 26 columns | Passed in Lichtenberg job `55819434` |
| Performance/scaling | Timing CSV on identical production-size cluster cases | FFT/MPI/I/O breakdown and strong/weak scaling | Not yet performed |

During preparation of the documentation, `git diff --check` passed and the
Python checkpoint, run-limit, and comparison test modules passed syntax
compilation. The comparison unit suite could not run in the local Windows Python
environment because NumPy is not installed. CUDA/MPI/HDF5 regressions require the
Linux GPU environment and were not rerun locally.

## Overall conclusions

The work since `f51e9b3` has primarily made the solver safer to operate and easier
to measure. We now have a reproducible case layout, complete restart state, a
single-file velocity schema, an optional reduced archive format, and timings that
can identify where runtime is spent. The communicator split and committed
asynchronous writer begin addressing checkpoint overlap without changing the
numerical solver.

The strongest numerical conclusion is that exact full-state restart works by
design and is guarded by bitwise regression. The strongest negative conclusion
is that a raw two-component initial condition is not safe; projection order
matters. The reduced projected representation is useful but approximate. The
performance infrastructure now passes a controlled N=32 Lichtenberg validation,
and the configuration migration passes the required N=512 correctness window.
Claims about production speedup, scaling, GPU-aware MPI, or asynchronous I/O
still require controlled production-size measurements.

## Remaining work

- Validate the asynchronous checkpoint writer with full/reduced, serial/parallel
  HDF5 equality and restart tests, and retain the scheduler logs.
- Store test logs and machine-readable validation summaries with each change.
- Benchmark synchronous versus asynchronous checkpointing at realistic sizes.
- Measure peak GPU and pinned-host memory, including the snapshot buffer.
- Run strong- and weak-scaling studies on the intended systems.
- Benchmark GPU-aware MPI, nonblocking exchange, collectives, hypercube patterns,
  and possible NCCL alternatives with identical numerical cases.
- Reorganize nonlinear/RK buffers and quantify the exact field-sized allocations.
- Implement and validate the GPU-resident dealiasing mask and remaining GPU
  wavenumber calculations.
- Add the run manifest containing configuration, scheduler script, Git revision,
  build options, executable hash, hardware/MPI information, and output checksums.
- Complete PDF, joint-PDF, autocorrelation, and plane-sampling work.
