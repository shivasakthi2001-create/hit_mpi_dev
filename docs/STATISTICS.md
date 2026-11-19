# Simulation statistics

Both RK2 and RK3 write a CSV file while the simulation runs. Configure it in
`run.conf`:

```text
stats_every = 50;
output: { root = "results/hit512"; };
statfile = "statistics/flow.csv";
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
| min_u, max_u, min_v, max_v, min_w, max_w | Signed minimum and maximum of each physical velocity component over all MPI ranks |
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
`calc_Umax2` CFL reduction with an optional physical channel for speed magnitude and signed component extrema,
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
  file = "raw/probes/probes.h5";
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
(default `output/energy_spectrum.csv` when no output root is configured) settings.
The supplied run.conf enables it and stores it below `results/hit512/statistics/`.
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
(default 5, positive when enabled), and file (default output/energy_budget.csv
when no output root is configured)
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
not an exact audit of all Runge-Kutta stage increments. New forcing-aware checkpoints preserve budget/turnover histories for an
unchanged restart. Legacy checkpoints and changed experiments begin a clearly
recorded new accumulation segment. More frequent budget sampling improves rate
integration but can add extra spectral reductions when cadences differ.

## Storage at N=512 for 500 steps

With scalar statistics, total plus component spectra, and energy budgets every
5 steps, plus 256 three-component probes every step:

| Output | Approximate size (decimal units) |
| --- | --- |
| Scalar CSV, 100 rows of 26 columns | 0.063 MB |
| Spectrum CSV, 100 x 444 rows, total plus 3 components | 5.662 MB |
| Budget CSV, 100 rows | 0.025 MB |
| Probe HDF5, 500 frames | 1.691 MB (measured prior run) |
| Combined diagnostics | 7.441 MB (7.10 MiB) |

These are diagnostic outputs only. A complete N=512 checkpoint contains all
three velocity components and is approximately 1.617 GB. With the supplied
100-step cadence, a 500-step run writes five checkpoints (the periodic step-500
write is also the final checkpoint). The combined final `velocity.h5` is about
1.617 GB. Checkpoints plus the final field therefore
use approximately 9.70 GB, excluding logs, build files, plots and pre-existing
initial conditions. Disabling diagnostic flags does not disable checkpoints.
Exact sizes may vary slightly with HDF5 metadata.

Extended diagnostic validation passed on the cluster: analytic CUDA/MPI and
CSV/FFT integration tests at N=32 with 1, 2 and 4 ranks, plus N=32 RK3 500-step
smoke runs with all diagnostics, budget only, and all optional diagnostics off.
The smoke tests exercised mismatched cadences (scalar 5, spectra 9, budget 7)
and measured forcing input close to the configured 1.0. No N=512 production
simulation was launched. Logs and storage calculations are saved in
`runs/extended-statistics-validation/`.

## Configurable RK3 checkpoints

`application.checkpoints.every` controls the periodic checkpoint interval at
runtime (default 30 steps when absent). Values <= 0 disable periodic writes.
`application.checkpoints.write_final` independently controls a final checkpoint
(default true). Set every=0 and write_final=false to disable all checkpoints.
`application.checkpoints.directory` selects their directory and defaults to `.`.
The old `application.snapshots` keys remain compatibility aliases. Relative paths are placed below
`application.output.root` when that optional root is configured.
`application.write.file` stores the final `u`, `v`, and `w` volumes together
with time, viscosity, and step metadata. Older configurations that omit `file`
and specify `write.U/V/W` continue to produce three separate files.
Likewise, `application.read.file` loads `u`, `v`, and `w` from one combined
initial-condition file; legacy `read.U/V/W` inputs remain supported. It also
auto-detects projected reduced initial files containing `v`, `w`, and `u_kx0`,
reconstructing the other U modes before the standard startup projection.

Optional `application.checkpoints.reduced=true` and
`application.write.reduced=true` select an approximate V+W+U(kx=0) format.
The missing U modes are reconstructed from spectral incompressibility when a
reduced checkpoint is resumed. Full storage remains the default because the
reconstruction is not bitwise exact; reduced files are intended for warm
restarts and archives, not ground-truth generation.
A reduced initial condition is suitable only when it was generated after the
full raw field passed through the solver's startup dealiasing and projection.
These settings control RK3; RK2 does not use this checkpoint writer.

Filenames encode the actual simulation step, for example
`checkpoint.00000100.h5`. Each file contains complete `u`, `v`, and `w` spectral
volumes and the `time`, `nu`, and `n_file` metadata required to resume. A final
checkpoint is skipped if that step was already saved periodically. With every=100,
a 500-step run saves five checkpoints (100,...,500). Interval changes require no
recompile. Existing checkpoint names are never overwritten, and incomplete writes
retain a `.tmp` suffix.

Set `application.restart.from` to a completed checkpoint path to continue its
field, absolute time, and step. `application.max_steps` remains the number of
additional steps in the new invocation, while `application.time` remains an
absolute end time. An empty `restart.from` starts from `read.U/V/W`.

Checkpoint cadence was validated with N=32 500-step RK3 smoke runs for omitted
settings, interval 125, final-only, periodic-only (120), and fully disabled.
Checks include filename steps, exact write counts (no duplicate final write),
and preservation of the configured final velocity output.
Logs are in `runs/snapshot-config-validation/`.

## Known limitations found during validation

The provided initial-condition datasets at N=32,64,100,128,256,512,768 violate
Hermitian symmetry on their kz=0 plane, including after initialization's current
dealiasing and incompressible projection. The compatibility setting `application.symmetry="legacy"` does not repair
this during initialization. Legacy RK3 calls imposeSymetry after its first step
(counter=0), so the first
spectral statistics sample includes nonphysical energy and the initial symmetry
repair appears as an artificial loss in the cumulative energy budget. At N=512,
the recorded initial spectral TKE is 2.350713 while the reconstructed real-field
TKE is 2.243204, a 4.8% overstatement. Enforce symmetry immediately after loading
and before the first forcing/statistics sample before relying on startup budgets.
The new `application.symmetry="direct"` path repairs conjugate pairs in memory
before initial statistics/forcing, and is required for Alvelius. Its numerical
validation is recorded separately in docs/jannis_implemented.md; source initial
fields and historical ground truth remain unchanged.

Older `hit.1024.*.h5` files created before the checkpoint implementation contain
only one `u` plane and cannot be used in `restart.from`. Only the new
`checkpoint.<step>.h5` files are complete restart state.

RK3 uses application.max_steps and application.time to determine its
step count. Checkpoint cadence and diagnostic sampling intervals are configurable
independently of these limits.

Audit coverage includes analytic statistics, probes and full FFT/F/Fdt integration
on 1,2,4 MPI ranks, independent NumPy Fourier/physical-space references at N=512,
and direct checks of all 245 exported temporal-autocorrelation lag bins. The F
and Fdt maximum-speed paths are both checked against CPU reductions of the
actual shifted physical grid. These checks validate the collection formulas and
sampling; they do not make the initial Fourier symmetry defect disappear.

## Plot and compare statistics from multiple runs

`tools/compare_statistics.py` reads two or more header-bearing numeric CSV files,
including scalar `.dat` outputs. It requires Python 3.10+, NumPy and Matplotlib:

```sh
python -m pip install numpy matplotlib
python tools/compare_statistics.py runA.csv runB.csv runC.csv --labels A B C --stats tke mean_dissipation max_speed dt --output-dir comparison
```

Every selected statistic gets one overlay figure containing all runs and one
figure with the difference curves. PNG and SVG are exported by default. Each
statistic also gets a differences CSV with run/reference labels, x coordinate,
both aligned values, and the resulting difference. comparison_summary.json
records the input paths, selection, alignment, comparison pairs, selected spectrum
times and maximum absolute differences. Input files are opened read-only. Existing
plots in the chosen output directory are replaced when re-running the command.

Select columns using --stats (space or comma separated), or combine groups:
--energy, --velocity, --length-scales, --turnover, --budget, --spectra,
--autocorrelation. Group columns that are not present in every run are skipped
with a warning. Explicitly requested columns missing from any run cause an error.
Without selection flags, all shared statistics are plotted. --all also selects
all shared statistics. --list-stats lists available columns without plotting.

```sh
python tools/compare_statistics.py A.csv B.csv --energy --turnover
python tools/compare_statistics.py A.csv B.csv C.csv --stats tke --reference 2
python tools/compare_statistics.py A.csv B.csv C.csv --stats tke --pairs all
python tools/compare_statistics.py A.csv B.csv --stats tke --difference-mode percent
python tools/compare_statistics.py A.csv B.csv --stats dt --plots overlay --formats png pdf
python tools/compare_statistics.py A.csv B.csv --stats tke --xmin 0.01 --xmax 0.05
```

--reference is a 1-based input-file number, default 1. Default difference curves
are each other run minus that reference. With --pairs all, every pair is plotted;
the later-listed run minus the earlier-listed run determines its sign, and
--reference is unused. --plots accepts both (default), overlay, or difference.
--difference-mode accepts signed (run-reference, default), absolute
(abs(run-reference)), relative ((run-reference)/reference), or percent (100 times
that ratio). Relative/percent values at a zero denominator are undefined and
masked, not shown as zero. --zero-threshold additionally masks denominators whose
absolute value is at most the supplied threshold. Signed original-unit differences
are generally better for comparing velocity means close to zero.

Overlays connect original samples at their actual coordinates. Default difference
curves use linear interpolation on the union of both runs' coordinates within
their overlapping range. There is no extrapolation. --alignment exact instead
uses only exactly equal coordinates, which is useful for matching simulation
histories but can leave few shared samples when adaptive timesteps differ.
--xmin/--xmax select the comparison interval. Undefined NaN values (e.g. the first
energy-budget derivative) remain gaps; interpolation does not bridge them.
Duplicate/unsorted x coordinates and infinite values are rejected.

Spectrum files contain repeated times, so explicitly select a spectrum:

```sh
python tools/compare_statistics.py spectrumA.csv spectrumB.csv --x shell --spectrum-time 0.05 --spectra
python tools/compare_statistics.py spectrumA.csv spectrumB.csv --x shell --spectrum-time last --stats energy_u energy_v energy_w
python tools/compare_statistics.py budgetA.csv budgetB.csv --budget
python tools/compare_statistics.py acfA.csv acfB.csv --x lag_time --autocorrelation
```

A numeric --spectrum-time selects each run's nearest available stored spectrum;
it must fall within that file's stored time range. `last` selects each final stored
spectrum, which may describe different physical times. Actual selected times are
printed and included in legends and metadata; inspect them before interpreting
a spectrum difference. Component spectra integrate to half the corresponding
velocity variance, as described above. The plotting tool does not repair initial
conditions or correct already recorded startup statistics.

Run numerical/CLI regressions with:

```sh
python -m unittest discover -s tests -p test_compare_statistics.py -v
```

The regression covers unequal time grids, overlap clipping, exact alignment,
known signed/absolute/percentage differences, zero denominators, NaN gaps, missing
columns, reference/pair selection, snapshot selection, input-file protection,
and actual three-run PNG/SVG/CSV exports.

The six signed component extrema are appended to the scalar CSV (26 columns).
They share the maximum-speed physical-field pass, exclude FFT padding, and are
normalized by N^3. They use the existing `stats_every` cadence, with no extra FFT.
For PDF bins spanning a run, take the minimum of each `min_*` column and maximum
of each `max_*` column. These bounds describe sampled, phase-shifted grids only;
use `stats_every = 1` when PDFs use every timestep, and allow a margin for values
between grid points or obtained by probe interpolation. Use a new `statfile`
when starting a run: older CSV headers cannot be appended to this new format.

Interactive comparison: run `python tools/compare_statistics.py` without arguments.
Enter one CSV/.dat path per prompt, then a blank line after at least two files.
Next, enter column names (e.g. `tke mean_dissipation`), a group (`velocity`,
`energy`, `length-scales`, `turnover`, `budget`), or `all`. After each selection
has been plotted, the question repeats. Answer `no` to exit, or `list` to see
available choices. Invalid paths or selections can be corrected at the prompt.
Each successful selection is saved in a separate `statistics-comparison/plot-001`,
`plot-002`, etc. folder so earlier results remain available. Use `--output-dir`
to change the parent directory. Existing command-line usage is unchanged;
`--interactive` also starts the plotting loop with files supplied on the command
line. For spectra or autocorrelations, supply the existing `--x shell
--spectrum-time last` or `--x lag_time` options when starting interactive mode.

Run limits: `application.max_steps = 500;` sets the maximum number of additional
RK3 steps in this invocation. `application.time = 0.1;` sets the absolute end
simulation time, including time restored from `timeCounter.out`. The first limit
reached stops the run. Both settings are required and nonnegative; zero steps or
an end time already reached performs no integration. Missing, wrongly typed or
negative limits abort rather than silently using defaults. The last timestep is
shortened to reach the end time; its recorded `dt` is the value used by RK3.
The simulation clock keeps the requested double-precision endpoint (the CUDA
integrator's timestep remains float). Restart metadata is read on rank zero,
validated, broadcast, and saved with 17 significant digits. A restarted run gets
a fresh additional-step allowance. Changing these limits needs no rebuild.

Run-limit validation: N=32 on a V100, Slurm job 55533911, passed 17 real-solver
cases (step/time limits, 500 steps, shortened final timestep, restarts, zero or
already-reached limits, integer end time, and rejected missing/invalid settings).
FFT/statistics/probe integration also passed with one and two MPI ranks.

`application.CFL` controls the active RK3 timestep calculation (and RK2's existing
calculation). RK3 uses `min(CFL / ((N/3)*sum(component_abs_max)),
CFL*Re/(N/3)^2, CFL/Cf)`, then shortens the last timestep if the end-time limit
requires it. With forcing off, the forcing limit is infinite. CFL is required
and must be a finite positive numeric value representable as a float; missing,
wrongly typed, zero, negative, overflowing or underflowing values are rejected.
There is no fallback to 0.5. Changing CFL in `run.conf` needs no rebuild after
installing the updated executable. A stable CFL remains the user's choice.

CFL validation: V100 job 55534118 passed 27 real-solver CFL/run-limit cases,
including initial-dt scaling at CFL 0.25/0.5/1.0, agreement across one/two ranks,
rejection of invalid CFL values, and preserved end-time clipping. Existing
FFT/statistics/probe integration passed with one and two MPI ranks.

Before allocating CUDA/FFT resources or reading initial fields, startup validates
`application.NSS` and `application.RES` against compiled `NSS` and `RES`. Both
must be present, correctly typed and positive (RES must also be finite). NSS must
be an integer; RES accepts integer or floating-point notation. Numeric values
are compared exactly, with RES compared in double precision before its runtime
float conversion. A mismatch prints both configured and compiled values and
aborts all MPI ranks with a nonzero status. Rebuild using matching `HIT_NSS` and
`HIT_RES` (including explicit cache updates when needed), or use a matching
configuration. No silent defaults or tolerance hide a mismatched executable.

Startup consistency validation: V100 job 55534327 passed 40 combined regression
cases. Mismatched NSS/RES abort before GPU setup, field reads, or output creation,
including on two MPI ranks and for a RES difference hidden by float rounding.
Matching settings and existing timestep/CFL behavior passed, along with FFT,
statistics and probe integration on one and two MPI ranks.


## Alvelius forcing and sampled energy budgets

Implementation added 2026-11-05; N=32 smoke tests and N=512 first-50-step
validation passed. Long statistical validation remains deferred.
Compile both methods with CMake as usual. Select at startup in `application`:

```text
forcing = true;
forcing_method = "alvelius";  # default for older configs: "negative_damping"
energy_in = 1.0;
forcing_seed = 1000;          # or "RANDOM"; decimal uint64 strings also accepted
alvelius : { k_max = 2.0; k_peak = 1.5; sigma = 0.5; };
symmetry = "direct";         # Alvelius requires the pre-step plane repair
```

The fixed lower boundary is k_min=1, and k_max is exclusive. Require finite
energy_in>0, 1<k_max<=floor(sqrt(2)*N/3), 1<=k_peak<k_max, and sigma>0.
The shared energy_in feeds both target forcing power and the retained viscosity
formula. To run viscous decay, set forcing=false while retaining positive
energy_in; zero input is rejected. Settings are read once at startup.

One compact force realization is generated per accepted full timestep from its
starting velocity and actual endpoint-clipped dt, and added to every RK RHS
stage including the RHS history. Alvelius uses the existing advective/viscous
limits with configured CFL, without negative damping's CFL/Cf restriction.
The phase-shift generator is selected independently by `application.phase_shift.random`; see the phase-shift controls below.

For Alvelius the existing budget power_input column samples
<u_n.f_n> + dt/2*<|f_n|^2>, using the actual stored force coefficients and
real-FFT weights. The quadratic term supplies input even when the initial
velocity-force work is zero. This is an isolated-force increment estimator,
not exact full coupled RK-stage production. Spectral dissipation and trapezoidal
cumulative estimates retain their existing definitions and budget_every cadence.
No target-power or component-production columns are added. The extra sampled
production reduction is one scalar MPI_Allreduce at budget sampling times.

Typed forcing_metadata in full/reduced checkpoints records method, power,
spectrum, resolved seed and sampled budget/turnover history. Unchanged RANDOM
restarts reuse the saved numeric seed. Changed forcing settings produce explicit
old/new warnings and a new experiment; changed energy_in also reports changed
viscosity. New experiments must use fresh output paths. Missing legacy metadata
is reported as a new experiment rather than an exact stochastic continuation.
A `<statfile>.forcing.txt` sidecar records effective settings and checkpoint
parentage. Use fresh output paths for each invocation. Full checkpoints on the
direct path are checked for kz=0 symmetry without silently changing their state.

Direct repair exchanges packed kz=0 conjugate partners across kx-slab ranks,
averages original pairs, preserves zero mean, and repeats after each 1000
completed steps. The Nyquist plane is removed by the existing dealiasing rule.
Legacy repair remains selectable for the old-method preservation regression.
See docs/alvelius_forcing_decisions.md for the agreed staged test order.

## Directional spatial velocity correlations

`application.directional_correlation` is independent of scalar statistics,
energy spectra, budgets and probes, and is disabled by default:

```text
directional_correlation:
{
  enabled = false;
  every = 5;
  file = "statistics/directional_correlation.csv";
  spectrum_file = "statistics/directional_spectrum.csv";
};
```

When enabled, sample the unshifted starting Fourier velocity after dealiasing,
before the first nonlinear RHS, at global steps divisible by `every`. There is
no temporal accumulation and no change to the evolving velocity. Absent/off
allocates no correlation workspace, creates no correlation files, and performs
no correlation kernels, transforms, copies or MPI collectives.

The nine autocovariances are C_ii(r e_a) = <u_i'(x) u_i'(x+r e_a)>_x, for
velocity components i=u,v,w and separation axes a=x,y,z. Output includes the
covariance, its normalization rho=C(r)/C(0), and integer-grid separations
r=2*pi*lag/N, lag=0..N/2. A zero-variance component has C=0 and rho=NaN.
No isotropy, spatial-mean-zero, or solenoidality assumption is needed for the
power calculation; the complete k=0 mode is explicitly omitted. An axis-DC
bin still contains fluctuations with nonzero perpendicular wavenumbers.

Fourier storage is [local kx][global ky][kz>=0]. Global kx is local_x+IGLOBAL;
physical-space y slabs must not be substituted. A stored interior kz mode
represents an omitted partner (-kx,-ky,-kz), whose power is deposited into the
MIRRORED 1D bin for each axis. Boundary planes kz=0 and kz=N/2 have no omitted
partner and are not doubled. A compact reduction over COMPUTE_COMM gives rank
zero all nine COMPLETE length-N signed power spectra. Only that owner executes
nine local batched 1D inverse cuFFT transforms. Thus no rank performs an x-iFFT
on a partial x slab; no distributed 3D FFT or volume-sized transpose is added.

For a normalized Fourier coefficient a(k)=u_hat(k)/N^3, the signed marginal is
P_i^(a)(q)=sum_(k_a=q)|a_i(k)|^2, excluding k=0. It is power, not half-energy:
summing any directional component spectrum gives that component variance.
The unnormalized cuFFT inverse gives C directly; no additional division by N.
The spectrum CSV retains all N signed bins, including axis DC and Nyquist.

Both output paths resolve under application.output.root. Files are created
exclusively; unchanged restarts use fresh paths and can be concatenated in
post-processing by their absolute step/time. There is no accumulated correlation
state to checkpoint. Existing outputs are never appended or overwritten.

At N=512, every enabled rank has 2.25 MiB block-histogram scratch plus 36 KiB
local powers and 36 KiB pinned host powers. Rank zero additionally holds 72 KiB
complex GPU data, 72 KiB pinned host results, and the cuFFT plan/workspace (size
chosen by cuFFT). Host recorder vectors are allocated once. Default-off has none
of these allocations. No buffers are allocated/freed per sample. For larger
N, a global histogram fallback avoids exceeding the shared-memory launch limit.

Timing uses correlation_total, correlation_mpi, correlation_wait (host visibility
wait including queued GPU work), and correlation_output. GPU-event builds also
separate gpu_correlation_reduce, gpu_correlation_ifft, gpu_correlation_d2h and
gpu_correlation_h2d. These overlap existing diagnostics/step regions and are not
additive. Timing-disabled compilation removes the instrumentation.

Analytic test: build with HIT_BUILD_STATISTICS_TESTS=ON and run
`mpirun -np 1/2/4 ./directional_correlation_test`. It covers oblique modes,
nonzero means, x-slab partners, kz=0, Nyquist, zero fields, all signed bins and
all periodic lags, repeated calls and byte-identical input preservation.
`tests/directional_correlation_reference.py` additionally compares exported
spectra/correlations with NumPy and (N=32) direct periodic physical products.
Full validation status and commands are recorded in docs/jannis_implemented.md.


## Independent restart and retained field snapshot intervals

`application.checkpoints.every` controls restart checkpoints (completed global
steps); <=0 disables periodic restarts. `write_final` independently requests a
final restart, including a zero-step invocation. `overwrite=false` keeps the
existing numbered checkpoint files. Opt into a rolling restart with:

```text
checkpoints:
{
  reduced = false;
  every = 1000;
  write_final = true;
  overwrite = true;
  file = "raw/checkpoints/restart.h5";
  directory = "raw/checkpoints";
};
snapshots:
{
  enabled = true;
  every = 5000;
  directory = "raw/snapshots";
};
```

`checkpoints.file` is used only for rolling output. Without an explicit file it
is `restart.h5` inside `checkpoints.directory`. All paths resolve under
`application.output.root`; `directory` retains its numbered-checkpoint meaning.
Snapshots are independently enabled and require a positive interval. They are
numbered `snapshot.00005000.h5`; no automatic final snapshot is added when its
interval is not due. Both schedules use absolute completed steps across restarts.
Old configurations without the new fields keep their previous behavior. The
historical `snapshots.every/directory/write_final` checkpoint aliases remain
supported when the snapshots group has no new `enabled` member.

Snapshots use the same full Fourier-field checkpoint format (including restart
metadata), not physical-space velocities. They inherit `checkpoints.reduced`;
reduced files have `.reduced.h5` suffixes for numbered output and the existing
approximate warm-restart semantics. Full output remains exact and the default.

If both schedules are due (including a forced final restart), the solver captures
and writes one field. After successful HDF5 close, the retained snapshot is a hard
link to that completed file. Subsequent rolling updates write a fresh exclusive
`.tmp` file and atomically rename it onto `restart.h5`, leaving old snapshot inodes
unchanged. An unreferenced old restart inode is released by the filesystem.
Retained numbered outputs are published exclusively and never replaced. A stale
`.tmp`, existing snapshot, conflicting diagnostic path, or cross-filesystem
coincident save is an error; the previous restart remains available if preparation,
writing or hard-link publication fails. This is atomic visibility after HDF5
close, not a guarantee against filesystem/power failure without durable storage.
A failure between the snapshot link and restart rename can leave a valid new
snapshot alongside the previous restart; the simulation reports the error.

The synchronous, shared-writer and per-GPU parallel-writer paths use the same
publication helper. The union of due steps performs one D2H capture and one HDF5
write, no extra FFT or GPU allocation. Publication metadata operations remain
inside checkpoint disk timing; capture/network/disk timers remain separate and
overlapped timings must not be added. Filesystem publication/inode tests and the
N32-then-N512 integration suite are in `tests/checkpoint_publication_test.cpp`
and `tests/checkpoint_retention_test.py`. Validation evidence/status is recorded
in `docs/jannis_implemented.md`.


The older `application.write` final-field dump remains independent for backward
compatibility. To avoid a separate final dump when the final checkpoint already
provides the desired field, set `write.file="-"` and any configured legacy
`write.U/V/W` names to `"-"`. This does not disable the final restart controlled
by `checkpoints.write_final`.


### Timestep-varying phase-shift controls

```text
phase_shift : { random = true; seed = 2000; };
```

Place this group inside `application`. `random=true` generates three fractions
in [0,1) for each absolute completed-step index, using host Philox4x32-10 and
counter `(step_low32, step_high32, component, 0x50485331)`. The first output
word's upper 24 bits divided by 2^24 produce an exactly representable float.
The counter domain is separate from Alvelius forcing. RK2/RK3 retain their
existing three substep offsets and signs; only the base shift varies.
All compute ranks generate the same base shift without a new per-step collective.

`random=false` deliberately reseeds libc `rand` each step, repeating the same
three fractions. Set `seed=1000` for the historical sequence. This mode is for
comparison/testing, and its sequence is libc-platform dependent. An absent
group retains repeated seed 1000; a present group requires a Boolean `random`.
An omitted seed defaults to 2000 in varying mode or 1000 in repeated mode.
The supplied run.conf explicitly enables varying mode.

Seeds accept a nonnegative integer, a decimal uint64 string, or `"RANDOM"`.
Repeated-mode seeds must fit unsigned int; RANDOM in that mode resolves a
32-bit key. RANDOM means resolve once at startup, not draw a new key each step.
An unchanged RANDOM restart restores the parent's resolved key.

All full/reduced, synchronous/asynchronous checkpoint writers save the captured
`phase_shift_metadata` dataset: four little-endian uint64 values
`[version=1, varying, RANDOM_selector, resolved_seed]`. Absolute time/step remain
in the existing checkpoint fields; no evolving RNG state is needed. The phase
controls, RNG version and counter convention are recorded beside flow statistics
in the existing `.forcing.txt` provenance file.
Missing phase metadata is explicitly classified as a legacy/new experiment;
changed mode, key or seed selector likewise warns and resets sampled accumulation
histories while retaining parent time/step and velocity. Existing protection of
new-experiment output paths applies. Malformed phase metadata is fatal.

Repeating and varying trajectories intentionally diverge; historical ground-truth
regression uses repeated seed 1000. This option does not itself establish that
aliasing or the observed component-energy deficit has been removed.
