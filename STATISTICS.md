# Simulation statistics

Both RK2 and RK3 write a CSV file while the simulation runs. Configure it in
`run.conf`:

```text
stats_every = 50;
statfile = "output/statistics_small.dat";
```

Set `stats_every = 1` to sample every time step; values <= 0 disable statistics.
Missing parent directories are created. Rank 0 writes the header and flushes
each row, so the file can be inspected during a run. All quantities include all
MPI ranks and use the solver's nondimensional units.

Rows describe the dealiased velocity **before** a sampled step.
`time` is that state's simulation time and `dt` is the step about to be taken.
Step zero is sampled, then every `stats_every` steps (including after a restart). Sampling does not
change the velocity or the time stepping.

| Column | Definition |
| --- | --- |
| time | Simulation time (double precision in RK3) |
| tke | Turbulent kinetic energy: 0.5 * (variance_u + variance_v + variance_w) |
| mean_dissipation | Mean viscous dissipation: nu * sum_k |k|^2 * |u_hat(k)/N^3|^2, with nu = 1/Re |
| u_rms | sqrt(2*tke/3) |
| vorticity_rms | sqrt(Re*mean_dissipation), for incompressible periodic flow |
| kolmogorov_length | (nu^3/mean_dissipation)^(1/4) |
| taylor_length | sqrt(15*nu*u_rms^2/mean_dissipation) |
| taylor_reynolds | u_rms*taylor_length/nu |
| kmax_eta | (sqrt(2)*N/3)*kolmogorov_length |
| mean_u, mean_v, mean_w | Spatial mean velocity components (Fourier zero mode) |
| variance_u, variance_v, variance_w | Spatial means of (u_i - mean_i)^2 |
| max_speed | max_grid sqrt(u^2 + v^2 + w^2) on the first substep's phase-shifted physical grid, excluding FFT padding |
| dt | Upcoming time step length |
| integral_length | (3*pi/4) * sum(E_mode / abs(k)) / tke, excluding k=0 |
| turnover_time | integral_length / u_rms |
| accumulated_turnovers | Trapezoidal integral of 1/turnover_time between statistics samples |

Variances are computed directly from nonzero Fourier modes using Parseval's
identity and double precision accumulation. The real FFT's zero and Nyquist
planes have weight 1; interior planes have weight 2. These spectral statistics
are collected before the first nonlinear RHS evaluation. Maximum speed is
collected inside that evaluation, immediately after the existing inverse FFT
has made all three velocity components available in physical space. Only the
first substep of a sampled step requests this reduction. RK3 extends its existing
`calc_Umax2` CFL reduction with an optional fourth result for speed magnitude,
reusing its GPU launch, device buffer, and asynchronous host transfer. The three
component maxima used for CFL retain their existing calculation. No statistics-specific
velocity copy or inverse FFT is performed.

The physical maximum uses the same randomly phase-shifted grid as the nonlinear
term and CFL calculation. A sampled grid maximum can therefore differ from the
previous unshifted-grid diagnostic. Means, variances, and dissipation retain
their spectral definitions and are invariant under this shift. The CSV is
written after the first RHS evaluation has determined the upcoming `dt`.

The original nine diagnostic columns retain their positions. Column 2 now
explicitly excludes mean-flow kinetic energy. Length scales that would be
undefined at zero dissipation are written as 0. Appending to an existing file
requires an identical CSV header; use a new `statfile` name for legacy files.

## Regression check

On a CUDA/MPI machine, configure with `-DHIT_BUILD_STATISTICS_TESTS=ON`, build,
then run `mpirun -np 1 ./build/statistics_test` and
`mpirun -np 2 ./build/statistics_test` in a suitable GPU allocation.
The analytic field includes a nonzero mean, independent component fluctuations,
a Nyquist mode, and deliberately invalid FFT padding. A uniform-flow case checks
that mean-flow energy is excluded from turbulent energy and dissipation.


## Fixed Eulerian probes

The optional `application.probes` group controls 256 fixed points in the
periodic volume:

```text
probes:
{
  enabled = true;
  file = "output/probes.h5";
  interpolation_order = 8;
};
```

Without this group, probes are disabled. The current run.conf enables them.
Probe output is independent of `stats_every`: one sample is recorded before
every full RK2/RK3 time step, using only its first nonlinear evaluation.
A 500-step fresh run records steps 0 through 499; the final state at step 500
is not an additional sample. Times and upcoming step lengths are saved as
float64, so variable time steps are retained for temporal-correlation analysis.

Positions are generated reproducibly with one jittered point in each cell of
an 8x8x4 partition of [0,2*pi)^3. The seed is 1729; offsets are at most 0.2 of a
cell from its center. This RNG does not affect the simulation's random shifts.
Coordinates are fixed and independent of grid resolution and MPI rank count.

The sampler uses the physical velocity already available for the nonlinear
term. Since the solver applies exp(+i*k*Delta), that field is u(x+Delta).
Each probe is evaluated at x_probe-Delta using periodic tensor-product Lagrange
interpolation (4, 6, or 8 points per axis; default 8). The physical array has
layout [local y][global x][padded z]. Each rank samples the stencil nodes it
owns; MPI sums these partial values, including stencils crossing slab or box
boundaries. FFT padding is excluded. There is no extra inverse FFT, halo
exchange, or full-field gather. Only 256x3 partial values per rank are reduced.
Interpolation is approximate: compare orders 6 and 8 when assessing sensitivity
of temporal correlations, especially for energy near the grid cutoff.

Rank 0 writes an extendible HDF5 file and flushes it after every sample:

| Dataset | Shape | Type | Meaning |
| --- | --- | --- | --- |
| positions | (256, 3) | float64 | Fixed x, y, z in nondimensional radians |
| velocity | (samples, 256, 3) | float32 | Normalized u, v, w at fixed positions |
| time | (samples,) | float64 | Simulation time before the step |
| dt | (samples,) | float64 | Upcoming step length |
| step | (samples,) | int64 | Global step counter |
| phase_shift | (samples, 3) | float64 | Actual first-substep Delta, in radians |

Grid size, interpolation order, seed, units, and sampling conventions are stored
as file attributes. The velocity payload is 1.46 MiB for 500 steps, plus small
time/coordinate/metadata overhead. An existing compatible file can be appended
to only with increasing step counters and times; an incompatible or incomplete
file causes a clear error. Use a new output path for a fresh run.

For temporal autocorrelation, correlate each probe's velocity fluctuations in
time and average across positions. Use actual time lags or explicitly resample
the nonuniform time axis. For homogeneity, compare time means and variances at
locations or spatial regions, accounting for sampling uncertainty and startup
transients. Probe recording does not itself assume stationarity or compute
these estimates.

With `HIT_BUILD_STATISTICS_TESTS=ON`, `probe_test` tests phase correction,
periodic/MPI boundaries, axis ordering, padding exclusion, and interpolation
convergence. Run with 1, 2, and 4 MPI ranks on a grid of at least 16 points.

The end-to-end `probe_integration_test` uses the actual solver FFT and both
nonlinear evaluators. It verifies fixed coordinates, HDF5 shapes and append,
phase metadata and time precision, and unchanged velocity, nonlinear RHS and
time-step length when probes are enabled. Example (use a fresh output directory):

```sh
cmake -S . -B build-probe-tests -DHIT_NSS=32 -DHIT_RES=2.0 \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DHIT_BUILD_STATISTICS_TESTS=ON
cmake --build build-probe-tests --target probe_test probe_integration_test -j 2
probe_test_dir=$(mktemp -d)
for ranks in 1 2 4; do
  mpirun -np "$ranks" ./build-probe-tests/probe_test
  mpirun -np "$ranks" ./build-probe-tests/probe_integration_test \
    "$probe_test_dir/probes-$ranks.h5"
done
```

Choose the CUDA architecture for the test GPU (75 for T4, 70 for V100).
Tests passed on Lichtenberg at N=32 with 1, 2 and 4 ranks. Maximum error was
below 4e-7 in the smooth mixed-mode interpolation test and 2.6e-6 in the full
FFT/nonlinear test. These bounds describe the test fields, not an error bound
for arbitrary turbulent fields.

## Optional energy spectrum

`application.energy_spectrum` has independent `enabled` (default false),
`every` (default 5, must be positive when enabled), and `file`
(default `output/energy_spectrum.csv`) settings. The supplied run.conf enables it.
Set `enabled = false` to skip all spectrum kernels, MPI communication and output.
It still works with `stats_every = 0` and probes disabled.

Both RK2 and RK3 sample after dealiasing, before the first nonlinear substep,
using the Fourier velocity at the reported simulation time. No extra FFT is
performed. Only compact shell sums are copied from GPU and reduced to rank 0.
The scalar statistics append three columns: integral_length, turnover_time, accumulated_turnovers.
The first 17 columns retain their positions; choose a new scalar output file if its existing header is older.

The CSV has `step,time,shell,energy` (plus the optional component columns below), with one row per shell per sample (including
empty shells). It is created exclusively: choose a fresh file for each run,
including restarts, to protect existing data. Parent directories are created.
For the 2*pi domain shell m includes m-0.5 <= |k| < m+0.5. Energy is the sum of
0.5*|u_hat/N^3|^2 over the shell, with real-FFT multiplicity 1 at kz=0 and Nyquist,
2 elsewhere. The zero Fourier mode is excluded; summing shells recovers the TKE
from the scalar statistics. All stored modes are covered; shells beyond the
solver's dealiased cutoff are empty. At N=512 there are 444 shells, indices 0..443.
CUDA accumulation and MPI reduction use double precision. At each sample the
GPU uses about 0.87 MiB scratch for N=512; only 444 doubles per rank are transferred
to the host. CSV text is larger than the raw floating point storage estimate.

The analytic statistics regression checks individual shells, real-FFT Nyquist
weighting, zero-mean exclusion, and agreement of integrated spectrum with TKE
on multiple MPI ranks.

Spectrum validation: full solver build and analytic/CSV integration tests passed
on the cluster (N=32, Tesla T4, CUDA architecture 75) with 1, 2 and 4 MPI ranks.
Logs are saved in `runs/energy-spectrum-validation/`. No production run was launched.

## Integral scale and accumulated turnovers

The integral scale uses the exact radial wavenumber of each Fourier mode,
not the rounded shell label. It is the isotropic-equivalent longitudinal
integral scale; the trace spectrum alone does not give directional integral
scales in an anisotropic field. It is calculated during the existing scalar
statistics pass and does not depend on enabling spectrum output.

Turnover time is T=L/u_rms. Accumulated turnovers integrate dt/T with the
trapezoidal rule on actual statistics sample times. They start at zero at the
first sample of each solver invocation, including a restarted invocation; no
history is inferred from old CSV rows. Counts refer to the reported sample time,
not the end of its upcoming step. With every=5 a 500-step run ends its scalar
series at step 495. Decrease stats_every for finer temporal quadrature. For zero
TKE, L and T are NaN and the turnover integration uses a zero rate.

## Component spectra and energy budget flags

In application.energy_spectrum, `components = true` adds
`energy_u,energy_v,energy_w` to each spectrum row. Each component integrates to
half its variance, and their sum is the total energy column. The GPU builds
three histograms in one pass; the total is formed from them on the host.
`components = false` keeps the original total-only kernel/output. The default
is false when absent. `enabled = false` disables both total and component spectra.
At N=512 component histograms use about 2.61 MiB temporary device memory per rank.

application.energy_budget has independent enabled (default false), every
(default 5, positive when enabled), and file (default output/energy_budget.csv)
settings. The supplied run.conf enables it at every=5 and enables components.
When budget and scalar samples coincide, their Fourier reduction is shared.
When only the budget is sampled, no physical-space maximum is requested.
No new FFT is used. Budget output is also created exclusively at a fresh path.

The measured instantaneous input is Cf*sum_{0<|k|<kf} weight*|u_hat/N^3|^2,
matching the actual linear forcing term and its strict cutoff in RK2/RK3 (kf=2).
It uses the current forcing coefficient, rather than assuming that input always
equals the nominal ENERGY_IN. With forcing disabled Cf=0 and measured input=0.
The zero mode is excluded consistently with TKE.

Budget CSV columns: step,time,tke,power_input,dissipation,dk_dt,budget_residual,
interval_dt,cumulative_input,cumulative_dissipation,cumulative_residual.
The interval derivative is (K_now-K_previous)/(t_now-t_previous).
Residual = derivative - (trapezoidal mean input - trapezoidal mean dissipation).
Cumulative inputs/losses integrate the sampled rates with the trapezoidal rule;
cumulative residual is K_now-K_initial-cumulative_input+cumulative_dissipation.
Initial derivative and interval residual are NaN, cumulative values are zero.
These are diagnostics of temporal sampling error and numerical energy imbalance,
not an exact audit of all Runge-Kutta stage increments. Histories restart at the
first sample of each invocation. More frequent budget sampling improves rate
integration but can add extra spectral reductions when cadences differ.

## Storage at N=512 for 500 steps

With scalar statistics, total plus component spectra, and energy budgets every
5 steps, plus 256 three-component probes every step:

| Output | Approximate size (decimal units) |
| --- | --- |
| Scalar CSV, 100 rows of 20 columns | 0.048 MB |
| Spectrum CSV, 100 x 444 rows, total plus 3 components | 5.662 MB |
| Budget CSV, 100 rows | 0.025 MB |
| Probe HDF5, 500 frames | 1.691 MB (measured prior run) |
| Combined diagnostics | 7.426 MB (7.08 MiB) |

These are diagnostic outputs only. Existing RK3 snapshot writing every 30 steps
leaves 16 snapshot files for this run (the final write replaces snapshot index
16), measured at 1,078,992,916 bytes each in the previous N=512 run. Three final
velocity files are 538,970,112 bytes each. Those field outputs add
18,880,796,992 bytes, about 18.88 GB (17.58 GiB). Combined with diagnostics the
run produces about 18.89 GB, excluding logs, build files, plots and pre-existing
initial conditions. Disabling diagnostic flags does not disable these field
snapshots. Exact sizes may vary slightly with CSV signs and HDF5 metadata.

Extended diagnostic validation passed on the cluster: analytic CUDA/MPI and
CSV/FFT integration tests at N=32 with 1, 2 and 4 ranks, plus N=32 RK3 500-step
smoke runs with all diagnostics, budget only, and all optional diagnostics off.
The smoke tests exercised mismatched cadences (scalar 5, spectra 9, budget 7)
and measured forcing input close to the configured 1.0. No N=512 production
simulation was launched. Logs and storage calculations are saved in
`runs/extended-statistics-validation/`.

## Configurable RK3 snapshots

`application.snapshots.every` controls the periodic snapshot interval at runtime
(default 30 steps when absent). Values <= 0 disable periodic snapshots.
`application.snapshots.write_final` independently controls a final snapshot
(default true). Set every=0 and write_final=false to disable all these snapshots.
The three final velocity files configured under application.write remain separate.
These settings control RK3; RK2 does not use this snapshot writer.

Filenames now encode the actual simulation step: hit.1024.00030.h5,
hit.1024.00060.h5, etc. The prefix is retained for compatibility, even at other
resolutions. The stored n_file value likewise contains the actual step.
A final snapshot is skipped if that step was already saved periodically, and
otherwise gets its own filename. A 500-step run with every=30 and write_final=true
therefore saves 17 snapshots (30,...,480,500), preserving the step-480 state.
With every=100 it saves five snapshots (100,...,500). Interval changes require
no recompile after this implementation has been built. Use a fresh run directory
to avoid overwriting snapshots from previous invocations at the same step.

The storage totals above describe the previous runs with the old final overwrite.
With the new default interval of 30 and final writing enabled, N=512 field outputs
increase by one snapshot (about 1.079 GB), to about 19.96 GB for 500 steps.

Snapshot configuration validated with N=32 500-step RK3 smoke runs for omitted
settings, interval 125, final-only, periodic-only (120), and fully disabled.
Checks include filename steps, exact write counts (no duplicate final write),
and preservation of the three separately configured final velocity outputs.
Logs are in `runs/snapshot-config-validation/`.

## Known limitations found during validation

The provided initial-condition datasets at N=32,64,100,128,256,512,768 violate
Hermitian symmetry on their kz=0 plane, including after initialization's current
dealiasing and incompressible projection. Initialization does not yet repair
this. RK3 calls imposeSymetry after its first step (counter=0), so the first
spectral statistics sample includes nonphysical energy and the initial symmetry
repair appears as an artificial loss in the cumulative energy budget. At N=512,
the recorded initial spectral TKE is 2.350713 while the reconstructed real-field
TKE is 2.243204, a 4.8% overstatement. Enforce symmetry immediately after loading
and before the first forcing/statistics sample before relying on startup budgets.
This repair is not part of the present statistics changes.

The existing combined hit.1024.*.h5 writer saves full v and w volumes but only one
u plane. Its hardcoded 1024 prefix does not describe the grid resolution. These
snapshots are not complete three-component restart fields. The separately
configured final U/V/W HDF5 outputs contain complete components.

RK3 still uses a hardcoded 500-step loop; application.time does not determine its
step count. Snapshot cadence and diagnostic sampling intervals are configurable
independently of this limit.

Audit coverage includes analytic statistics, probes and full FFT/F/Fdt integration
on 1,2,4 MPI ranks, independent NumPy Fourier/physical-space references at N=512,
and direct checks of all 245 exported temporal-autocorrelation lag bins. The F
and Fdt maximum-speed paths are both checked against CPU reductions of the
actual shifted physical grid. These checks validate the collection formulas and
sampling; they do not make the initial Fourier symmetry defect disappear.
