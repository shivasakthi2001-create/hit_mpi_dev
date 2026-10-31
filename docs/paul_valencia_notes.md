# Valencia meeting notes — compressed

Meeting with Prof. Sergio, Valencia, October 2026.

## Main objective

- Improve multi-GPU performance and reduce GPU memory use.
- Keep numerical correctness measurable after every optimization.
- Make simulations, restarts, statistics, and performance results reproducible.

## 1. GPU communication and MPI

- Remove CPU staging; communicate GPU-to-GPU where possible.
- Investigate GPU-aware MPI and NCCL.
- Compare:
  - `MPI_Alltoall`;
  - `MPI_Isend` / `MPI_Irecv`;
  - hypercube communication;
  - `MPI_Type_vector` for noncontiguous data.
- Implement and validate synchronous communication first.
- Add asynchronous communication only after the synchronous baseline is correct.
- Overlap MPI with FFT work, for example sending one velocity component while
  transforming another.
- Reduce memory copies and transpositions.
- Keep FFTs and wavenumber loops on the GPU.

## 2. FFT and Runge–Kutta optimization

- Review the entire FFT workflow in every RK stage.
- Use the rotational nonlinear formulation:
  - Fourier vorticity: `omega_hat = i k x u_hat`;
  - physical nonlinear term: `R = u x omega`.
- Target sequence:
  1. Compute vorticity in Fourier space.
  2. Apply shifts and dealiasing.
  3. Run inverse FFTs.
  4. Compute nonlinear components one at a time.
  5. Reuse each buffer as soon as its old value is no longer needed.
  6. Run forward FFTs.
  7. Apply projection, viscosity, forcing, and the RK update.
- Reorder component calculations to minimize simultaneously live fields.
- Move remaining CPU wavenumber calculations into GPU kernels.
- Consider C++ field operators later for code clarity, after performance work.

## 3. GPU memory and dealiasing

- Inventory all GPU allocations and temporary arrays.
- Count the exact number of full-grid buffers; the rough target of 11 fields must
  be confirmed.
- Reuse buffers across velocity, vorticity, and nonlinear calculations.
- Avoid unnecessary velocity copies.
- Investigate storing two velocity components and reconstructing the third.
- Handle `kx = 0`, special Fourier modes, and mean velocities explicitly.
- Investigate memory savings from the 2/3 dealiasing rule.
- Precompute one GPU-resident dealiasing mask.
- Avoid extra dealiasing buffers.
- Confirm exactly where Fourier dealiasing belongs relative to physical-space
  operations.
- Measure allocated and peak GPU memory after initialization.
- Estimate memory requirements for `1024^3`, `2048^3`, and `4096^3` cases.

## 4. Initial conditions and simulation strategy

- Implement/improve Reynolds-number ramp-up.
- Start at lower resolution.
- Raise Reynolds number while the grid is still relatively small.
- Increase resolution/field size afterwards.
- Monitor kinetic energy during the transient.
- Determine when statistically stationary turbulence is reached.
- Monitor each velocity component and its mean.
- Put ramp-up parameters in the run configuration.

## 5. Configuration, output, and restart

- Standardize the configuration file.
- Include Reynolds number, domain size, grid, timestep controls, sampling cadence,
  and output settings.
- Use a consistent run directory separating:
  - configuration;
  - restart/checkpoint files;
  - `stdout` / `stderr` logs;
  - statistics;
  - PDFs/plots;
  - postprocessing `todo` and `done` work.
- Avoid unnecessary full-field output.
- Store velocity components together in one HDF5 file if practical.
- Store only state required for restart and postprocessing.
- Consider spectral vorticity output where useful.
- Record CMake/build options with every simulation.

## 6. Profiling and validation

- Add detailed `MPI_Wtime` measurements for:
  - FFTs;
  - MPI communication;
  - other computation;
  - total timestep time.
- Track current and peak GPU memory.
- Print status roughly every ten steps:
  - `t` and `dt`;
  - communication and computation time;
  - velocity minima and maxima.
- Run strong- and weak-scaling studies.
- Measure memory, communication, and runtime on JUPITER.
- Maintain an optimization list and test changes individually.
- Compare on the same machine with identical simulation parameters.
- Verify numerical correctness after every optimization.

## 7. Statistics, PDFs, and autocorrelation

- Sample statistics regularly, potentially every 1–5 steps.
- Use a preliminary run to measure velocity minima/maxima.
- Add about 10% margin when selecting PDF histogram limits.
- Store histogram/statistics parameters in the configuration.
- Calculate one-point velocity PDFs.
- Add two-dimensional joint PDFs from physical velocity fields.
- Investigate sampling at:
  - points;
  - lines;
  - planes;
  - three orthogonal planes.
- Prepare/implement autocorrelation calculations.
- Prefer accumulated statistics or small samples over full 3D field output.
- Separate online accumulation from later PDF postprocessing.

## Priority order

### Priority 1 — GPU communication

- [ ] Remove CPU staging from distributed FFT communication.
- [ ] Validate synchronous GPU-aware MPI.
- [ ] Add asynchronous communication and FFT overlap.
- [ ] Benchmark all candidate communication strategies.

### Priority 2 — Memory and FFTs

- [ ] Audit GPU buffers.
- [ ] Reorganize nonlinear/RK work for buffer reuse.
- [ ] Add a GPU-resident dealiasing mask.
- [ ] Remove unnecessary intermediate arrays and FFT transfers.
- [ ] Measure memory needs at increasing grid sizes.

### Priority 3 — Validation and profiling

- [ ] Time individual solver regions.
- [ ] Standardize logs and reproducible test cases.
- [ ] Compare numerical results after each change.
- [ ] Measure strong and weak scaling.

### Priority 4 — Simulation management and statistics

- [ ] Standardize configuration and output directories.
- [ ] Improve restart handling.
- [ ] Add Reynolds-number ramp-up.
- [ ] Integrate online statistics and velocity PDFs.
- [ ] Add autocorrelation and plane sampling.

## Questions to resolve

- Is the target really about 11 full-field buffers? Produce an exact accounting.
- Can two velocity components represent every required Fourier mode safely?
- Which HDF5 data is required for exact restart, and which routine field output
  can be removed?
- What dealiasing mask and memory layout should be used?
- How many preliminary PDF samples are needed, and what should be accumulated
  online?
- Which MPI strategy wins under controlled benchmarks on the target machines?

## Working rule

- Establish a correct baseline first.
- Change one optimization at a time.
- Record configuration, hardware, build options, timings, memory, and numerical
  differences for every comparison.
