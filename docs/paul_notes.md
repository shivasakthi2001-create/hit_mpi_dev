# Paul's implementation and validation notes

Last updated: 30 October 2026
Branch: `codex/new-file-structure`
Branch point: `f51e9b3` (`main-with-stats`)
Documented committed range: `9b6a858..6440159`

## Purpose and scope

This file records the simulation-management, restart, storage, and profiling work
done after the statistics branch. It also separates implemented work from
validation and performance measurements that are still pending.

The branch started from the existing statistics/probe implementation. Therefore,
the statistics, spectra, energy-budget, velocity-extrema, and fixed-probe features
are a foundation used and regression-tested here, but they are not new additions
of this branch.

## What we implemented

### 1. Structured run output (`9b6a858`)

- Added one optional `application.output.root` below which solver outputs are
  grouped by purpose.
- Standardized paths for checkpoints, final fields, probes, scalar statistics,
  spectra, energy budgets, restart metadata, and performance results.
- Added automatic creation of parent directories, but only when the associated
  output is enabled.
- Kept input paths independent from the output root.
- Preserved compatibility with old configurations when `output.root` is absent,
  with absolute output paths, and with the old `snapshots` configuration name.
- Added the proposed directory layout and operating instructions in
  `docs/OUTPUT_LAYOUT.md`.

The intended result tree is approximately:

```text
result/
├── raw/
│   ├── checkpoints/
│   ├── fields/final/
│   └── probes/
├── statistics/
├── restart/
├── performance/
├── plots/                 # reserved for post-processing
├── logs/                  # reserved for scheduler/launcher logs
└── cfg/                   # reserved for archived run configuration
```

### 2. Restartable checkpoints (`6bef129`)

- Added full simulation checkpoints containing all three Fourier-space velocity
  components plus simulation time, viscosity, and step number.
- Added configurable checkpoint cadence and an independent final checkpoint.
- Added `application.restart.from` so a new job can resume from a completed
  checkpoint rather than restarting from the initial condition.
- Checkpoint files are written as `.tmp` first and renamed only after HDF5 closes.
  An interrupted partial file is therefore not presented as a valid restart.
- Added metadata validation during restart, including time, step, and viscosity.
- Preserved the distinction between a complete checkpoint and the small
  `timeCounter.out` end-of-job status file.
- Added a two-GPU Lichtenberg Slurm example for segmented jobs and documented a
  pause/continue workflow.

### 3. Combined HDF5 velocity files (`c439274`)

- Replaced the preferred three-file `U`/`V`/`W` interface with one HDF5 file
  containing datasets `u`, `v`, and `w`.
- Stored `time`, `nu`, and `n_file` metadata with checkpoint/final-state files.
- Added combined-file reading for initial conditions and combined-file writing
  for final fields.
- Retained legacy three-file input and output support when the new `read.file` or
  `write.file` settings are absent.
- Updated the ISO512 initial condition reference to use the combined format.

### 4. Projected reduced state (`2a44bdf`)

- Added an opt-in reduced HDF5 representation containing full `v` and `w` plus
  only the `u_kx0` plane.
- Reconstruct `u` for all `kx != 0` modes from incompressibility,
  `u = -(ky*v + kz*w)/kx`; the stored plane covers modes for which division by
  `kx` is impossible.
- Added automatic detection and reading of reduced initial conditions and restart
  checkpoints.
- Added reduced checkpoint and final-output options.
- Added a projected reduced ISO512 initial condition produced after the solver's
  normal dealiasing and projection. Simply deleting `u` from the raw input was
  rejected because it changed the velocity L2 norm by 62.7% and removed roughly
  half of the energy after startup projection.
- Documented that this representation is approximate and should not replace full
  checkpoints for bitwise ground truth. At 512 cubed, the expected file size is
  about 1.079 GB instead of 1.617 GB.

### 5. Solver performance timings (`54b108e`)

- Added low-overhead timing, enabled at build time with `HIT_ENABLE_TIMING`.
- Added optional CUDA-event timing with `HIT_ENABLE_GPU_TIMING`; it is separate
  because device synchronization can affect performance.
- Excluded the first ten warm-up steps from the measurement window.
- Added regions for total run and RK step time, forcing/dealiasing, diagnostics,
  nonlinear RHS, RK updates, projection, FFTs, MPI collectives, MPI point-to-point
  calls, MPI waits, checkpoint I/O, and final I/O.
- Aggregate minimum, average, maximum, call count, and transferred-byte results
  across ranks and write them to `performance/timings.csv`.
- Kept timing code compile-time optional so it can be removed from production
  builds when required.

### 6. Isolated solver MPI communicator (`bdd19a3`)

- Scope: 15 files changed, 128 additions, 102 deletions.
- Added `src/mpi_context.c` and `src/mpi_context.h` to create and free a duplicate
  communicator owned by the solver.
- Routed FFT transposes, statistics, probes, checkpoint I/O, timing aggregation,
  setup, and RK synchronization through `COMPUTE_COMM`.
- Kept `MPI_COMM_WORLD` for process-wide fatal aborts.
- Adapted `probe_integration_test` to initialize and finalize the MPI context.
- This isolates solver message traffic and tags from tools or libraries that may
  also use `MPI_COMM_WORLD`, without changing the numerical algorithm.

### 7. Dedicated checkpoint post ranks (`6440159`)

- Scope: 8 files changed, 750 additions, 22 deletions.
Asynchronous checkpoint writing is implemented on top of the compute-communicator
split:

- `HIT_IO_RANKS` splits launched MPI tasks into compute and dedicated I/O ranks.
- I/O ranks do not initialize CUDA or enter the solver; they receive checkpoint
  commands and field data and write HDF5 in a service loop.
- Compute ranks copy one checkpoint into a bounded pinned-host snapshot buffer,
  queue nonblocking sends, and continue computing while the writer writes.
- At most one checkpoint is in flight. Before reusing the buffer, the solver waits
  for the preceding writer acknowledgement and outstanding sends.
- With one I/O rank, a serial writer receives all compute slabs and creates the
  existing single-file HDF5 schema.
- With a positive multiple of I/O ranks per compute rank, each local x slab is
  sharded among paired writers and written with parallel HDF5 hyperslabs.
- The normal synchronous checkpoint path remains the default when `HIT_IO_RANKS`
  is unset or zero. Final result output remains synchronous.
- Full and reduced checkpoint schemas, metadata, `.tmp` publication, and bounded
  MPI chunks are retained.

The implementation is committed. Cluster build and equality jobs are prepared,
but no resulting scheduler log is stored in this checkout. The feature therefore
still needs recorded validation and performance measurement before a speedup can
be claimed.

## What we tested

### CUDA/MPI solver regressions encoded in the branch

`tests/checkpoint_restart_test.py` exercises the real N=32 solver and checks:

- combined-file input against legacy three-file input;
- a continuous four-step run against a two-step plus restarted two-step run;
- bit-for-bit equality of the full step-4 checkpoint and final velocity file;
- creation, detection, and restart of reduced checkpoints;
- reduced files are less than 80% of the corresponding full file size;
- reduced initial/restart results remain within an absolute HDF5 tolerance of
  `1e-6` compared with the full representation;
- no checkpoint `.tmp` file remains after successful completion.

`tests/run_limits_test.py` exercises configuration and run control, including:

- rejection of missing, incorrectly typed, negative, or inconsistent NSS, RES,
  CFL, end-time, and step-limit values before GPU initialization or output;
- validation that configured NSS and RES match the compiled executable;
- CFL scaling on one and two MPI ranks;
- exact clipping of the final timestep to the requested end time;
- stopping by step limit, by time limit, at zero steps/time, and after 500 steps;
- finite positive timesteps and consistent statistics/restart metadata.

The inherited analytic/integration tests continue to cover:

- statistics kernels and energy-spectrum sums (`statistics_test`);
- fixed Eulerian probe interpolation orders 4, 6, and 8 (`probe_test`);
- FFT/F/Fdt/probe/HDF5 append integration, including preservation of velocity,
  nonlinear RHS, and timestep state (`probe_integration_test`);
- statistics-comparison alignment, differences, plot export, manifests, and input
  preservation (`tests/test_compare_statistics.py`).

Temporary N=32 Slurm jobs were prepared while developing the two newest commits:
two compute ranks for the communicator check, and two compute plus two paired
writer ranks for the post-rank check. Both compare step-2 and step-4 checkpoints
against the synchronous reference with `h5diff`. Those temporary job files and
their scheduler logs are not tracked in the current checkout, so their outcomes
cannot be independently reconstructed from repository evidence alone.

### Validation performed while preparing this note

- `git diff --check`: passed; no whitespace errors in the current changes.
- Python syntax compilation of the checkpoint, run-limit, and comparison test
  modules: passed.
- The comparison-tool unit suite could not run in the current Windows Python
  environment because NumPy is not installed.
- The full solver regressions were not rerun locally because this checkout does
  not have the required CUDA, MPI, HDF5, and multi-GPU runtime available on PATH.

## Current status relative to the optimization meeting

Completed or substantially advanced:

- reproducible output directory structure;
- restart/checkpoint management for segmented cluster runs;
- consolidated HDF5 velocity storage;
- an optional reduced state for storage/memory-I/O experiments;
- detailed timing separation for FFT, MPI, solver work, and I/O;
- solver MPI traffic isolated on its own communicator;
- dedicated checkpoint post ranks with bounded asynchronous transfer;
- numerical regression infrastructure for each storage/restart change.

Still open:

- benchmark and choose GPU-aware MPI/NCCL communication strategies;
- finish and validate dedicated asynchronous checkpoint writers on GPU nodes;
- compare synchronous and asynchronous checkpoint wall time and solver overlap;
- measure and document timings on JUPITER/Lichtenberg with identical cases;
- add strong- and weak-scaling results;
- measure peak GPU memory and produce the exact full-grid buffer count;
- reorganize RK/nonlinear-term buffers and reduce FFT/intermediate storage;
- implement the GPU-resident dealiasing mask and remaining GPU wavenumber work;
- add run manifests that archive the config, Slurm script, executable hash, Git
  revision, and output checksums;
- complete online PDFs, joint PDFs, autocorrelation, and plane sampling.

## Reproducibility notes

- Use full checkpoints for authoritative continuation and bitwise comparisons.
- Use reduced checkpoints only when the documented small reconstruction error is
  acceptable.
- Use a fresh output root for every continuation segment; not every diagnostic
  file is appendable.
- Compare optimizations on the same hardware with the same executable settings,
  MPI rank count, initial state, configuration, and timing warm-up.
- Keep test logs and `performance/timings.csv` with the run configuration so a
  reported speedup can be reproduced later.
