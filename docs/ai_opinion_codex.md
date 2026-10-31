# Codex opinion: preparing HIT-CUDA-MPI for large simulations

Review date: 2026-10-30
Branch: `codex/new-file-structure`
Reviewed commit: `6440159` (`Add dedicated checkpoint post ranks`)

## Scope and confidence

This is a static review of the complete solver path, CUDA kernels, MPI/FFT implementation, HDF5 and checkpoint code, diagnostics, build system, configuration, and tests. I did not run a large cluster benchmark in this review, so timing claims below are hypotheses to measure, not measured speedups.

I use these labels:

- **Definite**: directly visible in the current source.
- **Likely**: strongly indicated by the source, but the size depends on the machine and MPI stack.
- **Validate numerically**: an attractive change that may affect the method and therefore needs invariant and reference-solution tests.

For this document, a "large" case means roughly `1024^3` to `4096^3`, on many GPUs and multiple nodes.

## Short opinion

The next large-simulation limitation is not one slow arithmetic kernel. It is the combination of:

1. a very large number of full distributed FFTs per Runge-Kutta step;
2. host-staged all-to-all communication in the standard build;
3. too many permanently allocated full-grid work buffers;
4. a one-dimensional slab decomposition with one communicator-wide all-to-all;
5. serial/root-centred initial and final I/O, and an asynchronous checkpoint layout that only scales with either one writer or at least one writer per compute rank;
6. several hard large-size hazards: 32-bit products and indices, an optional pipelined FFT path with rank-count assumptions, and an energy-spectrum kernel whose dynamic shared memory is too large at `4096^3` on many GPUs.

My recommended order is therefore:

1. make size arithmetic and optional communication modes safe;
2. remove/lazily allocate unused full fields and print a memory preflight report;
3. establish a CUDA-aware distributed-FFT baseline, preferably by benchmarking a maintained library against the custom code;
4. generalize I/O aggregation and parallelize initial/final I/O;
5. only then fuse and tune individual CUDA kernels.

The two latest commits are a useful foundation: separating `COMPUTE_COMM` from `IO_COMM` makes future I/O staging possible. The current implementation is not yet a general M-compute-to-N-I/O design, however.

## What one RK3 step currently costs

The active RK3 loop performs three nonlinear right-hand-side evaluations: one `Fdt()` and two `F()` calls (`src/RK3.c:317-468`). Each RHS evaluation performs:

- three inverse transforms for velocity;
- three inverse transforms for vorticity;
- three forward transforms for the nonlinear result.

That is **27 distributed 3-D FFTs per time step**, before the symmetry operation. The first step and then every 1000 steps also execute six legacy distributed transforms in `imposeSymetry()` (`src/RK3.c:478-480`, `src/imposeSymetry.cu:38-58`).

In the normal CMake build, `PIPE_XFER` and `USE_GPU_MPI` are not defined. Every distributed transform therefore:

1. copies a complete local field from GPU to pinned host memory;
2. calls host-memory `MPI_Alltoall`;
3. copies a complete local field back to the GPU.

This is visible in `src/fft_overlap.c:337-341`, `src/fft_overlap.c:470-480`, `src/fft_overlap.c:582-586`, and `src/fft_overlap.c:716-726`.

For a cubic grid, one global in-place complex field is

```text
F_global = N * N * (N/2 + 1) * sizeof(float2)
```

At `N=4096`, one field is about **256.13 GiB globally**. The default path therefore stages approximately:

```text
27 transforms * 2 PCIe directions * 256.13 GiB
= 13.5 TiB of aggregate host-device traffic per RK step
```

It also redistributes about `27 * 256.13 GiB = 6.75 TiB` of aggregate field data through all-to-all operations per step, less self traffic. These are data-volume estimates, not measured network bytes, but they explain why the FFT/transpose path must be the primary scaling target.

## Memory audit

Let one local full field be:

```text
F = (N / P) * N * (N/2 + 1) * 8 bytes
```

where `P` is the number of compute ranks and there is one rank per GPU.

### Device allocations per compute rank

The standard setup reserves at least **16 full fields** before cuFFT work areas:

| Owner | Full fields | Evidence |
|---|---:|---|
| solution `u` | 3 | `src/setUp.c:370-372` |
| RK intermediate `uw` | 3 | `src/RK3.c:24-29` |
| nonlinear/RHS `r` | 3 | `src/RK3.c:38-44` |
| asynchronous FFT scratch `aux_dev` | 6 | `src/fft_overlap.c:133-145` |
| legacy/general `AUX` | 1 | `src/setUp.c:161-164` |
| **Total** | **16 F** | excludes all cuFFT workspaces |

There are six cuFFT plans across the legacy and active implementations. cuFFT auto-allocates a separate work area per plan by default, so real device use can be substantially higher than `16 F` (`src/fft.c:34-47`, `src/fft_overlap.c:72-98`).

### Host allocations per compute rank

The normal setup reserves **21 full host fields**:

| Owner | Full fields | Pinned? | Evidence |
|---|---:|---:|---|
| persistent initial/final `u_host` | 3 | no | `src/setUp.c:363-365` |
| legacy FFT staging | 2 | yes | `src/fft.c:51-63` |
| active FFT staging arrays | 12 | yes | `src/fft_overlap.c:133-145` |
| unused `aux_host1/aux_host2` in active FFT setup | 2 | yes | `src/fft_overlap.c:128-131` |
| legacy transpose subsystem | 2 | yes | `src/hit_cuda_mpi.c:25-40` |
| **Total** | **21 F** | **18 F pinned** | |

An asynchronous checkpoint adds another three pinned fields, for **24 host fields total and 21 pinned fields** while a snapshot exists (`src/async_checkpoint.c:424-446`). A synchronous checkpoint temporarily allocates three pageable fields instead (`src/RK3.c:174-187`).

Illustrative memory, excluding cuFFT workspaces, allocator overhead, diagnostic scratch, and HDF5 buffers:

| Grid and compute ranks | One local field | Device `16 F` | Host `21 F` | Host with async snapshot `24 F` |
|---|---:|---:|---:|---:|
| `512^3`, `P=2` | 0.251 GiB | 4.02 GiB | 5.27 GiB | 6.02 GiB |
| `1024^3`, `P=8` | 0.501 GiB | 8.02 GiB | 10.52 GiB | 12.02 GiB |
| `2048^3`, `P=32` | 1.001 GiB | 16.02 GiB | 21.02 GiB | 24.02 GiB |
| `4096^3`, `P=128` | 2.001 GiB | 32.02 GiB | 42.02 GiB | 48.02 GiB |
| `4096^3`, `P=256` | 1.000 GiB | 16.01 GiB | 21.01 GiB | 24.01 GiB |

At `4096^3 / 128`, about 36 GiB of the baseline host allocation is pinned; the checkpoint raises that to about 42 GiB pinned **per compute rank**. On a four-GPU node that is around 168 GiB of pinned host memory. NVIDIA explicitly warns that excessive pinned memory is a scarce system resource and can reduce overall system performance.

### Immediate memory reductions

These changes do not alter the numerical method:

- Remove the two unused pinned fields `aux_host1` and `aux_host2` from `setFftAsync()`.
- Remove `setTransposeCudaMpi()` and its two pinned fields after deleting the inactive `fftBack1T()`/`fftForw1T()` path. The active RHS uses the `_A`/`_B` functions instead.
- Allocate the three initial/final host fields only during input or output. They currently remain allocated during the full integration. A restart briefly has both the persistent three fields and three additional local read fields.
- Reimplement `imposeSymetry()` on the active FFT path. That permits deletion or lazy initialization of the legacy `fftSetup()` plans and its two pinned fields.
- After the legacy path is removed, `AUX` is only needed as a very small forcing scratch in the active RK3 path; it should not remain a full field.
- Replace six fixed FFT scratch/staging slots with a configurable ring. A memory-saving mode can process transforms through one or two slots; a throughput mode can use more slots if profiling shows useful overlap.
- Create cuFFT plans with caller-managed work areas and share one workspace among plans that never execute concurrently.

The first four host changes reduce the persistent host count from `21 F` to `12 F` without touching the active algorithm. A two-slot FFT ring could reduce it further to roughly `4 F`. On the device, removing full-field `AUX` and reducing six FFT scratch fields to two would reduce the visible baseline from `16 F` to about `11 F`, before considering deeper RK storage changes.

## Priority 0: fix before attempting very large runs

### 1. Convert size arithmetic and flattened indexing to 64 bit

**Definite.** Many kernels and launch wrappers use:

```cpp
int elements = NXSIZE * NY * NZ;
int h = i * NY * NZ + j * NZ + k;
```

Examples include `src/RK3_kernels.cu`, `src/dealias.cu`, `src/phaseShift.cu`, `src/calc_U_W.cu`, `src/calc_conv_rotor_new.cu`, `src/forcingCoefficient.cu`, and `src/transpose_kernels.cu`.

Several allocations are nominally assigned to `size_t`, but the multiplication of the three `int` dimensions occurs before multiplication by `sizeof(...)`; it can overflow before conversion. MPI transpose counts are also `int` (`NZ * myNx * myNy`).

Recommended fix:

- use `size_t` or `uint64_t` for element counts, offsets, and kernel grid-stride loops;
- cast the first multiplicand: `(size_t)NXSIZE * NY * NZ`;
- use 64-bit cuFFT planning APIs where needed;
- use MPI-4 large-count `_c` routines when available, or explicitly chunk transfers below `INT_MAX`;
- add checked multiplication helpers and abort during preflight on overflow.

### 2. Make FFT communication modes explicit and safe

**Definite.** `PIPE_XFER`, `USE_GPU_MPI`, `USE_TOGETHER`, and `USE_NB_COMM` are source preprocessor branches, not supported CMake options (`src/fft_overlap.c:293-298`). `setUp()` reads a runtime `PIPE_XFER` environment variable, but the runtime condition in the FFT is commented out. Setting the environment variable in the standard build therefore does not select the pipelined code.

The optional pipelined branch also uses `dest = RANK ^ iter`, which is only a valid all-peer schedule for a power-of-two rank count. Its event indexing reserves a hard-coded 128 event positions per FFT slot (`events[30 + 128*stid + iter]`), so slots overlap above 128 ranks and the fixed 1000-entry array is eventually indexed out of bounds.

Recommended fix:

- expose one validated CMake/runtime communication enum, for example `host_alltoall`, `host_pipeline`, `cuda_aware_alltoall`, and `library`;
- reject unsupported rank counts at startup rather than relying on XOR;
- dynamically size event/request storage, or use a bounded transfer-slot ring;
- test every compiled mode at rank counts 1, 2, 3, 4, and greater than 128;
- query CUDA-aware MPI support at runtime where the MPI implementation provides a query, rather than assuming it.

### 3. Replace the full-spectrum shared-memory histogram

**Definite.** `shellEnergy` allocates one complete spectrum histogram in dynamic shared memory per block (`src/statisticsKernels.cu:294-340`). With component spectra at `N=4096`, it requests about 83.2 KiB per block. That exceeds the default dynamic shared-memory limit on many NVIDIA GPUs, and the code does not opt in to a larger limit. Even where it launches, it reduces occupancy and has heavy shared-memory atomic contention.

Use tiled shell ranges, warp/block partial histograms written to global scratch, followed by a reduction. Keep the scratch allocation persistent. Add a host-side launch feasibility check so diagnostics cannot unexpectedly kill a long run.

### 4. Add a startup resource preflight

**Definite need.** Before allocating anything, rank 0 should print and all ranks should validate:

- local and global field elements/bytes;
- expected device fields, cuFFT workspaces, and free GPU memory from `cudaMemGetInfo()`;
- pageable and pinned host bytes;
- per-peer and collective MPI counts;
- selected communication mode and whether CUDA-aware support is active;
- rank/GPU/node mapping;
- expected full and reduced checkpoint sizes.

Fail collectively with `MPI_Abort` before partial initialization. Several current wrappers call `exit(1)` on only one rank, which can leave other ranks hanging. Some critical `cudaMalloc`, `cudaHostRegister`, and event-creation calls are also unchecked.

## Priority 1: changes with the largest scaling return

### 1. Stop staging every FFT through host memory

**Likely the largest speed improvement.** First benchmark a direct device-buffer all-to-all on the actual cluster. Open MPI/UCX, for example, can support CUDA device buffers in point-to-point and all-to-all calls when correctly built and configured.

Do not assume that "CUDA-aware" alone guarantees good performance. Measure:

- intra-node CUDA IPC/NVLink traffic;
- inter-node GPUDirect RDMA;
- host-staged `MPI_Alltoall`;
- device `MPI_Alltoall[v]`;
- point-to-point pipelining;
- a maintained FFT library.

My preference is to put the custom FFT behind an interface and compare it with **heFFTe** and **cuFFTMp** rather than continuing to add branches to `fft_overlap.c`. heFFTe already exposes slab/pencil choice, GPU-aware communication, and multiple reshape algorithms. cuFFTMp provides multi-process distributed FFT and reshape implementations based on NVSHMEM. Keeping the custom code is reasonable only if a reproducible benchmark shows that it wins on the target system.

### 2. Add a 2-D pencil decomposition for high rank counts

The current transform uses a one-dimensional slab decomposition: local `N/P x N x (N/2+1)` data and a global all-to-all across all `P` ranks. It requires both `NX` and `NY` to be divisible by `P` and limits useful scaling to roughly `P <= N` (`src/main.c:37-45`).

Slabs can be faster at smaller rank counts because only one global transpose is needed. At high rank counts, the communicator-wide all-to-all and the `P <= N` limit become the ceiling. A 2-D process grid/pencil decomposition adds a transpose stage but reduces each all-to-all to row/column subcommunicators and supports far more ranks. This should be a selectable strategy, not an unconditional replacement.

Also support uneven decomposition. Maintained libraries already handle non-divisible dimensions, which gives the scheduler much more freedom.

### 3. Generalize the new checkpoint I/O ranks

The dedicated post ranks are a good direction, but the present topology permits only:

- one serial I/O rank; or
- an I/O-rank count that is a positive multiple of the compute-rank count (`src/mpi_context.c:24-35`).

For 128 compute ranks, a practical 4- or 8-rank I/O aggregator group is currently invalid; the next parallel option is at least 128 I/O ranks. The one-writer path receives and writes every rank and component serially. A full `4096^3` checkpoint is roughly 768 GiB, so one writer is not a large-run solution.

Recommended design:

- allow arbitrary `M` I/O ranks for `P` compute ranks;
- map compute ranks to aggregators using node/topology-aware groups;
- receive several ranks per aggregator and write collective hyperslabs;
- bound the amount of staging memory per aggregator;
- expose backpressure and report checkpoint capture, transfer, and disk times separately;
- make initial-condition reads and final field writes use the same parallel path.

The current asynchronous submit still performs three blocking device-to-host field copies before computation resumes (`src/async_checkpoint.c:439-446`). For a reduced checkpoint it also transfers all of `u`, although only the `kx=0` plane is written. Copy and send only that plane for reduced output.

Parallel HDF5 collective hyperslabs are a direct incremental improvement. ADIOS2 is worth evaluating for production: BP5 supports aggregation and bounded shared-memory buffering, while SST directly supports M-writer-to-N-reader staging and RDMA.

### 4. Fix rank/GPU/topology setup

**Definite setup inefficiency.** GPU assignment gathers every hostname using `P` broadcasts, sorts the full list on every rank, and splits by hostname (`src/setUp.c:33-63`). Replace it with `MPI_Comm_split_type(..., MPI_COMM_TYPE_SHARED, ...)` to obtain the node-local rank.

Do not silently assign `local_rank % deviceCount`; fail if ranks oversubscribe GPUs unless oversubscription was explicitly requested. Record GPU UUID/PCI bus, CPU NUMA node, and NIC affinity. Bind each rank close to its GPU and NIC. For cuFFTMp/NVSHMEM, reserve the CPU cores required by its progress/proxy threads.

## Priority 2: GPU work after the FFT path is under control

### Remove repeated expensive math

- `calcWkernel()` computes `kk`, `sqrt`, `floor`, and `kl`, but `kl` is never used (`src/calc_U_W.cu:32-36`). Remove them immediately.
- `dealias_kernel()` calculates a square root and rounded shell index for every mode. Compare squared values instead, or use a precomputed/separable mask.
- One RK step currently invokes the full dealias kernel about ten times. Spectral differentiation and phase multiplication do not create new support, so several masks may be mathematically redundant. Audit this carefully and keep the output-of-nonlinearity mask; validate any removals against invariants.
- `shift_kernel()` executes `sincosf` for every mode on each shift. There are roughly nine full-field shifts per RK step. Use small one-dimensional phase tables for `kx`, `ky`, and `kz`, or otherwise exploit separability.
- Convolution kernels repeatedly divide by `N^3`; precompute `1/N^3` and multiply.

### Fuse work that rereads complete fields

- The RK update kernels recompute wavenumbers and project the same RHS in both `RK3_step_1` and `RK3_step_2` for each stage (`src/RK3_kernels.cu:4-228`). Investigate projecting the nonlinear output once, possibly fused with the final inverse phase shift, and remove duplicate projection arithmetic. **Validate numerically.**
- Fuse compatible dealias, phase, projection, and RK operations when it removes a complete global-memory pass.
- The current `copyVectorField(uw,u)` copies three complete fields every step. It is needed because the first nonlinear transform is destructive, but an out-of-place RHS schedule using FFT scratch may avoid this copy. Profile and validate before changing storage.
- The active transform uses one compute stream and one stream in each copy direction. Six additional `STREAMS` are created but are only referenced by inactive multi-transform functions. Remove inactive resources first; do not add more streams without a timeline showing an uncovered engine.

CUDA Graphs may reduce launch overhead once the repeated step is stable, but they will not solve the dominant all-to-all and full-field traffic. Kernel fusion is more valuable when it removes global-memory passes.

## Diagnostics can become a scaling bottleneck

### Probes

With the current `run.conf`, 256 probes are sampled every step. Each sample synchronizes the compute stream, performs an `MPI_Reduce`, extends five HDF5 datasets, writes five rows, and flushes the HDF5 file (`src/probes.c:186-216`).

Add `probes.every`, buffer many samples in memory, extend/write datasets in batches, and flush on checkpoint or every configurable number of samples. For large runs, send probe rows to an I/O rank. The probe data volume is small; metadata calls and forced synchronization are the problem.

### Statistics and spectra

- Spectral statistics, extrema, and spectrum code allocate/free device scratch at sampling time (`src/statisticsKernels.cu:259-288`, `src/statisticsKernels.cu:329-348`). Allocate persistent scratch once.
- `collect_spectral_statistics()` and spectrum output use device-wide synchronization (`src/statistics.c:77-97`, `src/statistics.c:169-188`). Replace it with explicit stream events and only synchronize the data actually consumed by MPI.
- Component spectra at `4096^3` need the tiled histogram described above.
- Spectrum CSV output writes thousands of formatted lines per sample. Buffer output, use a compact binary/parallel format for production, or decimate shells/sampling cadence.
- Step and maximum-velocity messages print every step despite comments suggesting a lower cadence (`src/F.c:128-130`, `src/RK3.c:489-495`). Make logging cadence configurable.

## Scientific and reproducibility checks

These are not accusations of wrong physics; they are items that deserve an explicit decision and regression test before scaling up.

### The "random" phase shift is identical every step

`genDelta()` calls `seedGen()`, and `seedGen()` calls `srand(1000)` every time (`src/random.c`). Therefore the same three base shifts are generated on every RK step. If a deterministic sequence is intended, seed once and store the RNG state. If a fixed shift is intended, compute it once and document it. If randomized phase-shift dealiasing is intended, this is a scientific bug.

### Dealiasing convention

The code uses a rounded spherical cutoff `sqrt(2)/3 * N`, not a per-axis 2/3 box. This may be intentional for this formulation. Document the exact retained-mode set and add a test that checks it, because replacing `sqrt` with a squared comparison must preserve the current boundary exactly unless the numerical method is deliberately changed.

### Precision and determinism

The field is single precision, while several diagnostics and time variables are double precision. That can be a valid performance choice, but a long `4096^3` production run should have documented acceptance tolerances for divergence, energy budget residual, restart equivalence, and rank-count dependence. MPI reduction order changes with decomposition and will change low bits.

## Code lifecycle and reliability

- `fftDestroy()` destroys only two of three legacy plans and is never called. Active plans, streams, events, cuBLAS handles, pinned buffers, device fields, request arrays, and solution fields have no complete teardown.
- The setup creates 1000 CUDA events and nine streams regardless of the selected communication path; most are unnecessary in the default path.
- `exit(1)` in a rank-local CUDA/cuFFT/cuBLAS/MPI error path can hang the rest of the job. Route fatal errors through a common `MPI_Abort` helper with rank and operation details.
- `MPI_DOUBLE` is used as a byte-size surrogate for `float2` in FFT transposes. It happens to have the same common size, but `MPI_BYTE` or an explicit contiguous-two-float datatype states the intent and is portable.
- Configuration access is not uniformly validated before dereferencing settings. Convert parsing into a single validated configuration object before CUDA/MPI resource creation.
- Move dormant RK2, cascade/tauS, legacy FFT, and legacy transpose code behind explicit build options or remove it after preserving history in Git. At present it allocates resources and obscures which path is production.

## What other large-scale codes and libraries do

| Project/practice | What it does | Relevance here |
|---|---|---|
| **heFFTe** | Distributed CPU/GPU FFTs; selectable slab versus pencil reshapes, GPU-aware MPI, and several communication algorithms. Its authors demonstrate scaling to thousands of GPUs. | A maintained baseline for replacing or validating `fft_overlap.c`; its options match the choices this solver currently hard-codes. |
| **cuFFTMp** | NVIDIA multi-process 2-D/3-D FFT and standalone reshapes using NVSHMEM; supports slabs, pencils/custom decompositions, and device-resident data. | Strong candidate on NVIDIA-only systems with the correct NVSHMEM/MPI stack. It also documents topology and CPU-binding requirements. |
| **2DECOMP&FFT** | Uses a 2-D process grid, supports slab and pencil decompositions, uneven distributions, CUDA-aware MPI/NCCL, profiling, parallel I/O, and CTest integration. | A good reference architecture for decomposition, testing, and I/O even if the Fortran library is not adopted. |
| **CaNS / CaNS-GPU** | A massively parallel DNS code using 2-D pencil-like decomposition and CUDA-aware MPI; the GPU work emphasizes keeping the domain resident on GPUs and validates against turbulent-flow benchmarks. Current CaNS also offers HDF5 and ADIOS2 I/O backends. | Closest application-level comparison: large DNS codes treat decomposition, GPU-resident communication, validation, and production I/O as first-class design concerns. |
| **Parallel HDF5** | All ranks open one file and write/read their own hyperslabs using MPI-IO; collective transfer is explicitly selectable and tunable. | Replace root plane-by-plane redistribution in `hit_mpi.c`; also useful for a moderate number of dedicated aggregators. |
| **ADIOS2 BP5/SST** | BP5 provides scalable metadata/aggregation and bounded shared-memory buffering; SST supports MxN staging and RDMA. | Natural match for arbitrary compute-to-I/O rank mapping and asynchronous checkpoints/analysis. |
| **MPI-4 large-count APIs** | Adds `_c` routines using `MPI_Count` while retaining legacy `int` APIs. | Removes the current count ceiling instead of relying on implicit `int` products. |

The common pattern is not one universal algorithm. Mature codes expose and benchmark multiple decomposition/communication strategies because slab versus pencil, GPU-aware versus host-staged, and collective versus point-to-point performance depend on message size, rank count, topology, and MPI implementation.

## Proposed implementation sequence

### Phase A: make measurements trustworthy

1. Keep the recently added timing framework, but add separate counters for local FFT, transpose kernels, D2H, MPI, H2D, diagnostics, checkpoint capture, checkpoint network transfer, and checkpoint disk time.
2. Report maximum time across ranks, not only rank 0.
3. Add GPU memory high-water, pinned host bytes, and bytes transferred per step.
4. Capture an Nsight Systems timeline for at least one steady step on one node and multiple nodes.
5. Run CUDA-aware OSU/MPI microbenchmarks on the same allocation before deciding the FFT transport.

### Phase B: safe and lean baseline

1. Convert all counts/indices to checked 64-bit arithmetic.
2. Fix the spectrum histogram and the optional pipelined path.
3. Add collective memory/count/topology preflight.
4. Remove unused host fields, streams, events, cuBLAS handles, and inactive transpose code.
5. Allocate input/output host memory only around I/O.
6. Manage/share cuFFT workspaces and implement complete teardown.

### Phase C: distributed FFT decision

1. Introduce a small FFT interface used by the RHS and symmetry code.
2. Implement a clean CUDA-aware all-to-all backend.
3. Benchmark the custom backend against heFFTe and, on NVIDIA systems, cuFFTMp.
4. Add pencil decomposition when scaling data shows slab all-to-all saturation.
5. Keep a host-staged fallback for portability, but use a small staging ring rather than 12 full pinned fields.

### Phase D: production I/O

1. Convert initial and final field I/O to collective hyperslabs.
2. Permit arbitrary dedicated I/O-rank counts and topology-aware aggregation.
3. Avoid sending unused `u` data for reduced checkpoints.
4. Batch probes/statistics and move their writes off the critical path.
5. Compare tuned parallel HDF5 with ADIOS2 BP5; evaluate SST if separate analysis/post-processing jobs are desired.

### Phase E: kernel and algorithm tuning

1. Remove dead square roots and replace repeated divisions with reciprocals.
2. Precompute/separate phase and wavenumber data.
3. Audit redundant dealias/projection passes.
4. Fuse kernels only when a profile shows saved memory traffic or launch cost.
5. Evaluate CUDA Graph capture after the control flow and communication backend are stable.

## Tests needed before trusting the changes

The repository has useful restart, run-limit, probe, and statistics tests, but CMake does not call `enable_testing()` or register them with `add_test()`. The GPU/MPI test executables are optional build targets rather than a repeatable matrix.

Add automated tests for:

- checksum, energy, divergence, and spectra across 1, 2, 3, 4, and 8 ranks;
- every FFT communication backend, including a non-power-of-two rank count;
- rank counts above 128 for the pipelined scheduler logic, using a dry-run/mock if hardware is unavailable;
- 64-bit byte/count calculations without allocating the full grid;
- full and reduced restart with a different rank count from the writer;
- synchronous checkpoint, one I/O rank, and multiple arbitrary I/O ranks;
- spectrum launch/scratch calculations for `N=2048` and `N=4096`;
- deterministic phase-shift behavior and the exact dealias mask boundary;
- `compute-sanitizer` on a very small grid;
- failure injection for allocation, HDF5, and MPI errors to ensure collective termination.

Performance tests should record results rather than use very tight pass/fail thresholds. Track step time, FFT transpose time, communication fraction, checkpoint capture time, and peak memory for a small fixed set of machines/configurations.

## What I would not optimize first

- I would not start by hand-tuning the cross-product kernel; it is surrounded by 27 distributed FFTs and full-field transfers.
- I would not add more CUDA streams until the timeline shows an idle copy or compute engine that can actually overlap.
- I would not use CUDA Graphs as the first scaling project; graphs reduce launch overhead, not global all-to-all volume.
- I would not enable lossy checkpoint compression without a scientific error budget and restart validation.
- I would not keep adding `#ifdef` combinations inside `fft_overlap.c`; use explicit backends with a shared tested interface.

## Primary references

- [NVIDIA cuFFTMp documentation](https://docs.nvidia.com/cuda/cufftmp/)
- [NVIDIA cuFFTMp performance considerations](https://docs.nvidia.com/cuda/cufftmp/usage/performances.html)
- [heFFTe plan options](https://icl-utk-edu.github.io/heffte/structheffte_1_1plan__options.html)
- [heFFTe paper: Highly Efficient FFT for Exascale](https://icl.utk.edu/files/publications/2020/icl-utk-1388-2020.pdf)
- [2DECOMP&FFT documentation](https://2decomp-fft.github.io/)
- [CaNS source and documentation](https://github.com/CaNS-World/CaNS)
- [CaNS-GPU paper](https://arxiv.org/abs/2001.05234)
- [Open MPI 5 CUDA-aware support](https://docs.open-mpi.org/en/v5.0.x/tuning-apps/networking/cuda.html)
- [NVIDIA CUDA Best Practices: data transfer and pinned memory](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html#data-transfer-between-host-and-device)
- [NVIDIA cuFFT caller-managed work areas](https://docs.nvidia.com/cuda/cufft/index.html#cufft-caller-allocated-work-area-support)
- [NVIDIA CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
- [HDF Group: Introduction to Parallel HDF5](https://portal.hdfgroup.org/documentation/hdf5/latest/_intro_par_h_d_f5.html)
- [ADIOS2 engines: BP5 and SST](https://adios2.readthedocs.io/en/latest/engines/engines.html)
- [MPI 4.1 large counts](https://www.mpi-forum.org/docs/mpi-4.1/mpi41-report/node40.htm)

## Bottom line

The code already has the essential shape of a GPU/MPI pseudo-spectral solver, and the recent configuration, restart, timing, and I/O-rank work makes it much easier to evolve. For genuinely large simulations, however, the current build spends too much memory and moves every FFT through host RAM. The highest-return project is a safe, measured, GPU-resident distributed FFT path plus a much leaner scratch-buffer lifecycle. Parallel MxN I/O and batched diagnostics come next. Kernel-level tuning should follow those architectural changes, not precede them.
