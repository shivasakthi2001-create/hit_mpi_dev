# Alvelius forcing: integration discussion and decisions

Created: 2026-11-04

Purpose: discuss the eight integration points and record the agreed results.

All starting proposals below are **proposals, not agreed decisions**. Work through
points 1-4 first, then resolve the implementation and validation details. After
we discuss a point, update its result and the overview. Use **Open**, **Agreed**,
or **Deferred**; record the reason and follow-up work as well as the choice.

The standalone generator already exists in
[forcingAlvelius.cu](../src/forcingAlvelius.cu),
[forcingAlvelius.h](../src/forcingAlvelius.h), and
[forcingAlveliusCore.h](../src/forcingAlveliusCore.h).
Its standalone CPU/CUDA tests passed at N=32 and N=512 before this discussion.
As of 2026-11-05, runtime/RK3 integration and direct symmetry repair are implemented
in the working tree. N=32 smoke tests and N=512 first-50-step validation passed; see
[jannis_implemented.md](jannis_implemented.md). The phase-shift change remains
unimplemented. Standalone tests do not replace required full solver validation.

| Point | Topic | Status | Agreed result |
|---|---|---|---|
| [1](#1-time-integration-strategy) | Time-integration strategy | Agreed | Option 3: one force realization held fixed through RK stages |
| [2](#2-forcing-spectrum-and-strength) | Forcing spectrum and strength | Agreed | Isotropic; k_min=1; configurable k_max=2, k_peak=1.5, sigma=0.5, shared energy_in=1.0 initially; normalize power and validate inputs |
| [3](#3-viscosity-policy) | Viscosity policy | Agreed | Retain existing formula; shared energy_in drives both forcings and viscosity |
| [4](#4-initial-field-symmetry) | Initial-field symmetry | Agreed | Direct plane-based conjugate-pair repair; first application before timestep; periodic correction retained |
| [5](#5-reproducibility-and-restarts) | Reproducibility and restarts | Agreed | Counter-based forcing and phase shifts with separate streams; numeric/RANDOM seed; unchanged restart continues; warn and accept admissible changes |
| [6](#6-gpu-application-and-error-checking) | GPU application and error checking | Agreed | Compact reusable buffers; ordered stream execution; efficient status checks; fatal-error policy; separate optional timing |
| [7](#7-energy-budget-diagnostics) | Energy-budget diagnostics | Agreed | Same sampled/trapezoidal budget as old forcing; Alvelius quadratic production estimator; no new target/component columns |
| [8](#8-configuration-and-validation-scope) | Configuration and validation scope | Agreed | Forcing then phase shifts, each N=32 then N=512 first 50; old-method ground-truth regression before shift changes; long tests later |

## Implemented status (2026-11-09)

The forcing portion is implemented and validated as separate generator, shared
power/viscosity, checkpoint/history, changed-experiment and RK3 integration
changes. Each passed N=32 smoke followed by N=512 first-50-step validation;
see the latest split entries in jannis_implemented.md for measured results.
Direct repair and its startup placement were committed separately.

Metadata reads now check the complete scalar compound schema before H5Dread.
Changed experiments protect parent counter paths and checkpoint directories,
including symlink/lexical aliases. The discussion/status notes below retain their
original dated context; later split records supersede earlier pending/limitation
statements for those implemented behaviors.

Counter-based forcing is enabled. The separately seeded, timestep-varying
phase-shift change remains deferred; random.c retains its existing repeated seed.
No long-run stationary-flow or stochastic-order claim is made by the short tests.

## 1. Time-integration strategy

**Decisions to make**

- Apply a separate stochastic forcing increment, or couple the force to the RK3
  stages? Define the precise ordering relative to nonlinear and viscous updates.
- Which velocity is used to enforce the zero velocity-force work constraint?
- Generate one random realization per accepted full timestep, or use a derived
  stochastic stage scheme? Specify how the stage increments are correlated.
- What deterministic and stochastic time accuracy is required, and how will it
  be checked?
- How is force amplitude normalized for that particular discrete update?

**Starting position for discussion**

Derive the update and discrete injected energy before wiring it into RK3.
The current amplitude normalization is for a force-only Euler increment. It
cannot be assumed correct for an arbitrary RK3 insertion. Use the actual accepted
and endpoint-clipped dt, and do not independently redraw stage forces without
accounting for their weights and correlations.

**Discussion notes**

User preference recorded on 2026-11-04: reaching a statistically stationary state
is the priority; exact agreement with a target kinetic energy is not required.
The generator parameter `power` specifies an energy-input rate, not a prescribed
kinetic energy. Stationary energy is an outcome of forcing and dissipation.

Agreed on 2026-11-04: use option 3. Generate the force from the velocity at the
start of the accepted full timestep, using the actual endpoint-clipped dt.
Hold the complete force vector fixed through every RK stage; do not redraw its
random coefficients or recompute its velocity-dependent phases within the step.
Generate a new realization for the next accepted timestep.

**Timestep policy agreed on 2026-11-05**

For Alvelius, initially select dt=min(dt_adv,dt_visc), using the configured CFL
(initial reference value 0.5). Omit the negative-damping-specific dt_f=CFL/Cf
limit only for Alvelius. Retain that limit and the existing timestep behavior
for negative damping. Do not introduce an additional dt_max, forcing-dependent
increment bound, or random-realization-dependent rejection/retry scheme in the
initial implementation. Apply end-time clipping before generating the force;
normalize the fixed full-step force using that actual accepted positive dt.
At rest, handle the zero advective rate explicitly and use the finite viscous
limit. Validate rest/weak-field operation and monitor for invalid values or
unstable growth; CFL=0.5 is not a proof of stochastic stability. Revisit an
additional restriction if subsequent evidence requires it.

This is an agreed implementation requirement recorded in documentation only.
The user explicitly requested no solver code changes yet.

**Result**

- **Decision:** Agreed: one force realization per accepted full timestep, included
  as an additive RHS term throughout RK3. No separate forcing kick.
- **Reasoning:** This follows the piecewise-constant-in-time interpretation of
  Alvelius forcing while allowing nonlinear and viscous terms to respond within
  the timestep. Statistical stationarity is the user's priority; exact target
  kinetic energy is not required. This choice does not establish stochastic
  third-order accuracy or exact full-step injected power.
- **Required changes and validation:** Wire the fixed force into the existing RK
  RHS and history weights so the force-only update is dt*f, with no force carried
  over accidentally from the preceding timestep. Verify the velocity-force
  constraint against the starting velocity, normalization using the accepted dt,
  and actual discrete injected energy. Follow N=32 smoke tests with the required
  N=512 regression; assess stationary injection/dissipation balance and timestep
  sensitivity in suitable longer runs. Solver integration and these validations
  remain pending; this document records the agreed design only.
- **Date agreed:** 2026-11-04.

## 2. Forcing spectrum and strength

**Decisions to make**

- Initial forcing band, peak, width, target power and seed.
- Isotropic forcing only for the first version, or additional anisotropy control?
- Keep the same band and target power as negative damping for the first physical
  comparison, or intentionally change them?

| Current generator parameter | Meaning | Agreed initial value |
|---|---|---|
| `k_min` | Inclusive lower band boundary; zero mode always excluded | Fixed at 1 |
| `k_max` | Exclusive upper band boundary | Initially 2; configurable |
| `k_peak` | Centre of the radial Gaussian | Initially 1.5; configurable |
| `sigma` | Standard deviation of the Gaussian | Initially 0.5; configurable |
| `power` | Target input rate P, supplied by shared `energy_in` | Initially 1.0; configurable |
| `seed` | Reproducible random-number key | Numeric forcing_seed or RANDOM; see point 5 |

**Starting position for discussion**

Start with isotropic forcing and retain the old band and target power where
possible. The current `forcing_kf` is an outer cutoff; it must not silently become
an Alvelius spectrum peak. For example, an exclusive upper cutoff of 2 requires
`k_peak < 2`. The API parameter names above are existing names; final run.conf
keys are part of point 8. Alvelius's Gaussian denominator c equals 2*sigma^2
for the current generator's definition.

**Discussion notes**

On 2026-11-04 the user chose isotropic forcing and an initial comparison using
exactly the same forced-mode band and target input power as negative damping.
The current run.conf has forcing_kf=2 and ENERGY_IN=1.0, so the initial Alvelius
band is 1 <= |k| < 2 and power=1.0. On the integer Fourier lattice this selects
the same nonzero modes as the old condition 0 < |k| < 2.
This matches the band and target power, not the negative-damping distribution
of input among modes or a prescribed stationary kinetic energy.

The four runtime-configurable parameters are k_max, k_peak, sigma and energy_in
(mapped to generator field power, P). Keep k_min fixed at 1 and document that boundary in
run.conf and run provenance. Seed policy belongs to point 5; final configuration
key names belong to point 8.

The user also approved these three requirements on 2026-11-04:

1. Initial Gaussian shape: k_peak=1.5 and sigma=0.5, with k_max=2 and P=1.0.
   The peak is midway through the initial band and the width spreads forcing
   across its available modes. These are starting values, not a unique match
   to the velocity-dependent injection spectrum of negative damping.
2. Shape-independent target power: normalize over the actual discrete forced
   modes, including real-FFT multiplicities. Changing k_max, k_peak or sigma
   redistributes forcing without changing the requested total input power P.
   For option 3, exact normalization of the force-only increment does not imply
   exact full-step input power in the coupled RK update; measure actual input.
3. Reject invalid configurations with a clear error and stop the simulation.
   Require finite values, k_max>1, 1 <= k_peak < k_max, sigma>0 and energy_in>0 (P=energy_in).
   The cutoff must also lie within the supported spectral range (currently
   k_max <= floor(sqrt(2)*N/3) for this generator). Disable forcing through
   its existing enable flag, retaining viscosity calculated from positive
   energy_in. The earlier P=0 disable option is superseded.

**Result**

- **Decision:** Agreed: isotropic forcing; fixed k_min=1; configurable k_max,
  k_peak, sigma and shared energy_in; initial values 2, 1.5, 0.5 and 1.0 respectively.
  Keep target power independent of spectrum shape through discrete
  normalization, and reject invalid configurations as specified above.
- **Reasoning:** Compare with the old forcing at the same band and target power,
  while allowing spectrum and strength changes through configuration. The
  initial Gaussian shape provides a defined starting case for that comparison.
- **Required changes and validation:** Implement and document runtime controls,
  fixed lower boundary, initial values and provenance. Validate range checks,
  clear failure for invalid inputs, energy_in>0 and forcing disabled via its flag. Check forced-mode membership and
  force-only discrete power normalization for changes to each spectrum control;
  assess actual coupled input power and statistical isotropy. Full solver
  integration and required N=32 then N=512 validation remain pending.
- **Date agreed:** 2026-11-04.

## 3. Viscosity policy

**Decision**

Agreed on 2026-11-04: retain the existing viscosity calculation and use one shared
configurable energy_in for both negative damping and Alvelius forcing. Supply
P=energy_in to the Alvelius generator; do not expose a separate Alvelius power
setting or retain a separate reference power for viscosity.

The retained mathematical relationship is:

```text
REYNOLDS = (sqrt(2)/3 * N/RES)^(4/3) * energy_in^(-1/3)
nu       = 1/REYNOLDS
```

**Discussion notes**

Changing energy_in intentionally changes both target forcing power and viscosity,
with nu proportional to energy_in^(1/3) for fixed N and RES. Selecting a different
forcing method alone leaves viscosity unchanged for identical configuration.
The initial energy_in=1.0 retains the old viscosity at the same N and RES.
This supersedes the initial proposal to decouple power from viscosity.

Require energy_in>0, including when forcing is disabled. Use the existing
forcing-enable flag to disable injection while retaining the viscosity derived
from positive energy_in. No zero-power fallback is needed or supported by this
policy. Point 8 records the agreed behavior.

**Result**

- **Decision:** Agreed: preserve the existing viscosity formula and use shared
  energy_in for both forcing methods and the viscosity calculation.
- **Reasoning:** Retain the existing relationship between forcing power, grid
  configuration and viscosity, with one consistent user-facing power control.
- **Required changes and validation:** Route the configured energy_in consistently
  into both forcing methods, viscous kernels, timestep limits, diagnostics and
  restart checks. Document the coupling and record energy_in and derived nu in
  run provenance. Confirm identical viscosity for either forcing method at the
  same configuration, backward compatibility at energy_in=1, and the expected
  scaling at other positive values. Validate positive input and the forcing-enable flag as specified in point 8.
  Solver integration and required N=32 then N=512 validation remain pending.
- **Date agreed:** 2026-11-04.

## 4. Initial-field symmetry

**Decisions to make**

- Which initial-condition file will be used, and does its Fourier field satisfy
  the required Hermitian symmetry?
- Reject invalid input or repair it explicitly? Specify the tolerance, repair
  procedure and how any modification is recorded.
- How are the required symmetry properties preserved through the integration,
  including stored kz=0 conjugate partners on different MPI ranks?

**Starting position for discussion**

Validate the input before enabling Alvelius forcing. Any repair must be explicit
and recorded. The generator assumes valid input symmetry and does not exchange
or repair distributed velocity partners. Preserve the original inputs and the
read-only ground truth for the legacy regression.

**Discussion notes**

Agreed on 2026-11-04: replace imposeSymetry's inverse/forward FFT round trip
with a mathematically defined direct Hermitian projection. For each stored
conjugate pair a=u(kx,ky,0), b=u(-kx,-ky,0), use their original values to write:

```text
a_fixed = (a + conjugate(b))/2
b_fixed = conjugate(a_fixed)
```

Apply this to all three velocity components. Make self-conjugate coefficients
real and preserve the zero-mean constraint. After dealiasing, only the kz=0
plane has retained modes requiring explicit pairing; verify that the kz=N/2
Nyquist plane remains zero. If a future supported layout retains Nyquist modes,
its conjugate constraints must also be handled.

The spectral layout is kx-slab distributed, so every compute rank owns part of
the kz=0 plane. Pack original partner values before updates, exchange the
required data across ranks using the established communication capabilities,
and avoid races or inconsistent pair results. Do not assume one partner rank
per slab; reversed indices may cross slab boundaries. Avoid full-volume FFTs.
A lower correction cost is expected from plane-only work and communication;
actual speedup has not been measured.

Move the first application to fresh-run initialization: after loading, reduced
reconstruction, dealiasing and incompressible projection, before initial
statistics and before the first forcing/timestep. Retain periodic correction
at 1000-step intervals, without the redundant correction after the first step.
Define exact restart handling under point 5 so startup repair does not silently
alter an otherwise valid saved state or break continuation semantics.

Use the 512-cubed initial field discussed here as a reference for defect and
repair checks. Repair in memory; preserve the source initial-condition files
and read-only ground truth. Record the correction and its energy change.

**Result**

- **Decision:** Agreed: replace imposeSymetry with direct conjugate-pair averaging
  of the retained boundary plane, including MPI partner exchange; move its first
  application before the first timestep and retain periodic correction.
- **Reasoning:** A defined Hermitian projection avoids relying on a C2R transform
  of invalid input and prevents an invalid initial field from reaching the first
  force calculation. Plane-only processing should reduce correction cost.
- **Required changes and validation:** Implement the projection, race-free MPI
  exchange, stream ordering and startup/periodic scheduling. Check symmetry,
  idempotence, incompressibility, zero modes, energy change and equivalence to an
  independent pair-averaging reference, including pairs split across ranks.
  Follow N=32 smoke tests with the required N=512 comparison. Startup repair is
  an intentional behavior change, so report resulting differences against the
  unchanged stored ground truth rather than claiming trajectory equality.
  Check periodic drift with Alvelius and benchmark correction timing under
  identical settings. Integration, numerical validation and speedup measurements
  remain pending.
- **Date agreed:** 2026-11-04.

## 5. Reproducibility and restarts

**Discussion notes**

Agreed on 2026-11-04:

1. Seed configuration: accept an explicit numeric forcing_seed or the RANDOM
   selector (quoted as "RANDOM" where required by run.conf syntax). For a fresh
   RANDOM run, choose one numeric seed at startup on one compute rank and
   broadcast it; never seed each rank independently. Log and save both the
   selector and resolved numeric seed in provenance and checkpoints so the run
   can be reproduced with an explicit seed. Keep forcing randomness separate
   from random dealiasing phase shifts.
2. Continuation: if seed and forcing configuration are unchanged, restore the
   resolved seed and absolute timestep counter and continue with the next draw.
   Interpret unchanged RANDOM on restart as continuation using the checkpoint's
   resolved numeric seed, not a request to rerandomize every launch. Fresh RANDOM
   runs choose a new seed; to change a restarted RANDOM run's realization, supply
   a different explicit numeric seed. Do not reset absolute time or timestep when
   beginning a changed-forcing experiment from a checkpoint.
3. Changed restart configuration: warn clearly with each changed forcing setting
   and its old/new values, then accept the change as a new experiment; no extra
   override flag is required. Record checkpoint parentage, resolved seed and the
   changes in provenance. Changes include seed/seed selector, forcing method,
   energy_in, band, peak and width. Recompute derived values consistently.
   This policy permits changed forcing experiments, not incompatible storage,
   grid layouts or invalid numerical inputs. Retain viscosity compatibility checks
   separately: energy_in changes nu under point 3, so a viscosity mismatch must
   be reported and handled explicitly rather than silently bypassing restart
   safeguards. Point 8 permits a deliberate changed-energy_in/viscosity experiment with explicit warnings and consistent new viscosity.
4. Reproducibility scope: require exact full-checkpoint continuation under the
   same build, configuration and execution layout. Require identical random
   words for a mode on the same grid across MPI repartitioning, but do not promise
   bitwise-identical turbulent trajectories across rank counts or GPU models.
   Validate reduced restarts with reported numerical tolerances because field
   reconstruction is approximate. Cross-resolution identity of random draws is
   not required; retain the current grid-dependent mode identifier.

For symmetry handling, resume valid full checkpoints without an extra startup
repair that modifies the saved field. Detect invalid checkpoints and handle them
explicitly; do not silently repair them while claiming exact continuation.

**Additional requirements agreed on 2026-11-04**

- Changed-configuration experiments: print a warning listing each changed setting
  and its old/new values, explicitly label the run as a new experiment, and start
  separate output files/run provenance. Do not append changed-configuration
  statistics to the previous experiment's files or overwrite its outputs. Preserve
  checkpoint parentage and absolute simulation time/step. Malformed parameters
  and incompatible checkpoint layouts must still stop the run; warning-and-accept
  does not waive validity checks. Point 8 permits deliberate changed-energy_in/viscosity experiments with
  explicit warnings and consistent use of the new viscosity.
- Random phase shifts: implement a timestep-varying random dealiasing shift whose
  sequence is restart-reproducible. Current src/random.c calls srand(1000) inside
  every genDelta(), so it repeats the same three draws each timestep; it does not
  currently advance a varying sequence or save RNG state in checkpoints. Replace
  that reseeding behavior with a reproducible sequence and preserve or reconstruct
  its indexing from checkpoint metadata. Keep its random stream separate from
  the Alvelius forcing stream, and ensure all compute ranks use the same shift
  for a given absolute timestep. Record the phase-shift seed and sequence version
  and counter layout. Counter-based generation is now the agreed choice for both
  Alvelius forcing and random phase shifts, rather than a proposal. Use distinct
  stream identifiers or an equivalently documented separation of keys/counters.
  Forcing draws are indexed by seed, absolute timestep and canonical global mode;
  phase-shift draws by seed, absolute timestep and component. Preserve conjugate
  pairing for forcing draws and rank-independent phase shifts. Save the resolved
  seed(s), algorithm/version and counter mapping in provenance/checkpoints; no
  evolving RNG state or regeneration of previous draws is needed. The standalone
  Alvelius core already uses counter-based Philox; phase-shift conversion and
  full solver restart integration remain pending. Exact key/counter assignments
  and the relationship between the two seed settings must be documented during
  implementation; the choice here does not silently equate their random streams.
  Changes to phase-shift settings must also be reported as changed experiments.

Changing from repeated to timestep-varying shifts changes numerical behavior and
must be documented and validated as its own behavioral change. Exact restart
continuation requires reproducing both forcing and phase-shift randomness;
restoring the Alvelius counter alone is insufficient. Legacy checkpoints lacking
phase-shift metadata cannot establish exact continuation of the new sequence;
handle and report that case explicitly.

**Defaults and legacy-restart policy agreed on 2026-11-05**

- Default forcing_seed=1000 and phase_shift_seed=2000; both accept numeric seeds
  or "RANDOM". Use Philox for both with distinct stream identifiers. The seed
  numbers are reproducible defaults, not claims of superior statistical quality.
- For unchanged RANDOM restarts reuse the saved resolved seed. Resolve fresh
  RANDOM seeds once and share them consistently across compute ranks.
- If a legacy checkpoint lacks required forcing or phase-shift RNG metadata,
  warn and accept it as a new experiment with configured settings and separate
  outputs. Do not claim exact continuation of an unrecorded random sequence.
- For unchanged restarts restore saved cumulative budget accumulators and partial
  interval state when available. For new experiments reset accumulators, preserve
  absolute simulation time/step and record the new accumulation origin. If old
  files lack accumulator state, explicitly mark a new accumulation segment rather
  than claiming continuous budget totals. Derivation-dependent budget additions
  remain deferred under point 7.

**Result**

- **Decision:** Agreed: configurable numeric/RANDOM forcing seed, logged resolved
  seed, counter-based generation for both forcing and phase shifts with separate streams, continuation of unchanged seed/configuration, warning-and-accept policy
  for admissible forcing changes, and the reproducibility scope above. Valid
  full checkpoints are not modified by an additional startup symmetry repair. Changed experiments use separate outputs, and timestep-varying phase shifts must reproduce across restarts.
- **Reasoning:** Support both independent fresh realizations and reproducible
  continuation, while allowing intentional new experiments from saved fields.
- **Required changes and validation:** Implement seed parsing, startup selection
  and broadcast, checkpoint metadata and comparison warnings; record provenance. Implement separate outputs for changed experiments and restart-reproducible timestep-varying phase shifts.
  Test numeric and RANDOM fresh runs, unchanged RANDOM/numeric restarts, explicit
  seed changes and other admissible forcing changes. Check full continuous versus
  resumed runs, all relevant RNG sequences, reduced-restart errors, and identical
  forcing random words across partitions. Verify shift variation between steps, exact per-step shift equality in continuous/resumed runs and rank consistency. Verify changed experiments cannot mix or overwrite earlier outputs. Handle missing metadata explicitly;
  legacy checkpoints cannot prove continuation of an unrecorded forcing sequence.
  Follow N=32 then N=512 validation. Validate intentional viscosity changes according to point 8. Solver integration and these validations remain pending.
- **Date agreed:** 2026-11-04.

## 6. GPU application and error checking

**Decisions to make**

- Where are the compact coefficients applied to existing spectral arrays, and
  with which integration weights? Coordinate this with point 1 and phase shifts.
- Which streams/events establish generation-before-application ordering?
- Check numerical status on the CPU at an existing completion point, or provide
  an on-device check before applying the force?
- How do invalid velocity/force data stop the complete MPI simulation reliably?
- Where are setup, generation, application and any transfers timed?

**Starting position for discussion**

Keep the compact buffers, allocate them once and reuse the existing spectral
arrays. Avoid an extra full-grid force array or FFT. Prefer the existing compute
stream where practical, with explicit dependencies for other streams.
The current status-copy API requires completion before the CPU can inspect the
flag; decide its placement instead of adding an unconditional early wait.
Use the existing forcing timing regions and preserve the timing-disabled path.
The generator itself requires no per-step MPI normalization collective.

**Discussion notes**

Numerical-error policy agreed on 2026-11-05:

- Reject malformed, nonfinite and out-of-range configuration values before
  integration; validate initial fields/checkpoint data and required metadata.
  Require energy_in>0 and use the separate forcing-enable flag under point 8.
- Use stable arithmetic: double-precision intermediate amplitude/phase
  calculations and stable discrete spectrum normalization, with checks before
  conversion to single-precision device coefficients. Check that accepted dt
  is finite and positive, and preserve the existing timestep stability limits.
- Handle valid degeneracies explicitly. A rest state or zero phase-constraint
  denominator permits a free random phase; it must not cause division by zero
  or be classified as a simulation failure. Preserve the specified force norm,
  divergence constraint and conjugate pairing in that branch.
- Distinguish negligible Gaussian-tail coefficient underflow from losing meaningful
  prescribed forcing. Do not abort solely because an individual negligible tail
  weight becomes zero. Define, document and test the allowed normalization/power
  error and the threshold for meaningful loss during implementation; no numerical
  tolerance is agreed yet. Unrepresentable non-negligible forcing must not be
  silently replaced by zero or clamped.
- Account for small accepted endpoint-clipped timesteps: force amplitude scales
  as sqrt(P/dt), while the velocity increment scales as sqrt(P*dt). A large force
  caused by tiny dt is not by itself physical instability, but representation and
  finite-value checks still apply. Do not modify the accepted dt or target power
  silently to hide an overflow.
- If nonfinite velocity, meaningful unrepresentable forcing, or a CUDA failure
  remains, issue a clear error with compute/world rank as applicable, absolute
  timestep, failure type and relevant dt/power or mode information where available.
  Terminate the complete MPI simulation through the established fatal-error path;
  do not let other ranks hang in collectives or silently accept invalid outputs.
  Check CUDA enqueue errors and asynchronous completion errors as well as the
  generator's separate numerical-status flag.
- Prevent implementation-related failures with checked reusable allocations,
  bounds-safe kernels and explicit stream/event dependencies. Numerical checks
  and their host visibility must be placed so they do not introduce an unnecessary
  synchronization or MPI collective on every step. Exact placement is delegated to implementation under the agreed policy below.

The remaining four integration choices were also agreed on 2026-11-05:

1. GPU application: allocate compact mode/force/status buffers once and reuse
   them. Add the fixed per-timestep coefficients to existing spectral RHS arrays
   with the RK current/history weights agreed under point 1. Account consistently
   for the dealiasing phase-shift coordinate convention. Avoid a full-volume
   forcing array, additional FFT, and repeated timestep allocation/free.
2. Stream ordering: use the existing compute stream where practical for generation
   and application, preserving generation-before-use and use-before-overwrite.
   Introduce explicit CUDA event dependencies when other streams access the
   buffers; do not rely on implicit ordering across streams.
3. Status-check placement: use an existing completion point for host inspection
   where possible, with an on-device guard if needed to prevent invalid force
   application. Do not add an unconditional early CPU/GPU wait or per-step MPI
   collective solely for checking. Resolve and document the exact location during
   integration, checking both numerical status and asynchronous CUDA errors before
   accepting step outputs. Any unavoidable extra synchronization must be justified
   and its cost reported; correctness takes precedence over hiding the wait.
4. Timing: preserve the optional framework and timing-disabled path. Assign GPU
   generation and force application distinct asynchronous CUDA-event measurements
   within the forcing timing hierarchy. Track any D2H status copy, MPI, H2D,
   setup and host diagnostics in their appropriate separate regions. Do not add
   device synchronization solely to read a timer. Reduce results over the compute
   communicator and report maxima and responsible ranks; report timing-on overhead
   under identical benchmark conditions and do not sum overlapped regions.

**Result**

- **Decision:** Agreed: compact reusable GPU buffers, existing spectral RHS/RK
  application, compute-stream ordering with explicit cross-stream dependencies,
  status checks at existing completion points where possible, separate optional
  timing, and the numerical prevention/fatal-error policy above.
- **Reasoning:** Detect invalid configuration early, support valid degenerate
  states, and prevent invalid simulation results without silently changing the
  forcing model or treating every negligible tail underflow as fatal.
- **Required changes and validation:** Implement all agreed application, ordering,
  status, timing and numerical safeguards. Verify force-only dt*f accumulation,
  compact-buffer reuse, phase-shift consistency, event dependencies and status
  visibility. Benchmark generation/application and checking overhead with timing
  enabled/disabled and identical rank/GPU placement and output cadence.
  Test invalid config/input, rest and degenerate constraints, amplitude limits,
  negligible tails versus meaningful loss, tiny positive dt, CUDA/status failures
  and whole-job termination across MPI ranks. Establish and report tolerances;
  validate status ordering before accepting output. Follow N=32 smoke tests then
  required N=512 validation, and measure any synchronization overhead. These
  integrated safeguards and tests remain pending.
- **Date agreed:** 2026-11-05 (all point-6 design choices agreed; implementation details and validation pending).

## 7. Energy-budget diagnostics

**Final scope agreed on 2026-11-05**

Use the same sampled energy-budget approach for Alvelius as for existing negative
damping. This supersedes the earlier request for exact RK-stage production/loss
accounting, component production outputs and every-step injection accumulation.
The user currently wants total sampled production and dissipation, with the
existing cumulative trapezoidal estimates and residual.

**Definitions and sampling**

- Preserve sampled kinetic energy K and instantaneous spectral dissipation
  epsilon = nu*<|grad u|^2> from the starting velocity field, using existing
  Fourier normalization and real-FFT multiplicities.
- For negative damping retain production P_sample = Cf*forced_power, its existing
  cadence, arithmetic and behavior for the old-method preservation regression.
- For Alvelius use the sampled force-only finite-step production estimator:

  ```text
  P_sample = <u_n . f_n> + (dt/2)*<|f_n|^2>
  ```

  Calculate this from actual starting velocity/force coefficients and accepted,
  endpoint-clipped dt. The linear term is constrained to zero mathematically but
  its finite-precision contribution can be included. The quadratic term is
  essential. Do not output only <u_n.f_n> or substitute configured energy_in
  for a calculated quantity. This is the energy-input rate of the isolated
  force increment, not an exact measurement of the full coupled RK-step input.
- Because force amplitude depends on accepted dt, schedule the Alvelius production
  calculation after force generation while retaining access to the original
  starting-state quantities. Do not accidentally combine production at one state
  with dissipation/time metadata from another state.
- Keep the existing budget enable flag, output file, columns and budget_every
  cadence. Leave target energy_in in config/provenance without a repeated target
  column. Do not add component production or per-stage outputs for this scope.
- Between consecutive budget samples at times t_a and t_b, retain the existing
  trapezoidal estimates:

  ```text
  DeltaE_input_est = (t_b-t_a)*(P_a+P_b)/2
  DeltaE_diss_est  = (t_b-t_a)*(epsilon_a+epsilon_b)/2
  residual = (K_b-K_a)/(t_b-t_a) - (P_a+P_b)/2
             + (epsilon_a+epsilon_b)/2
  ```

  Accumulate these estimates into cumulative input/dissipation/residual as before.
  Use actual elapsed simulation time, including variable timesteps. Even with
  budget_every=1 these are sampled estimates, not exact RK-stage energy totals.
- Reuse spectral workspaces and reductions where dependencies allow. Accumulate
  rank-local scalar sums then combine them for global output. No extra FFT or
  RK-stage communication is required by this definition; any additional scalar
  MPI reduction due to the post-generation dependency must be documented and
  measured, not assumed free. Other scalar statistics retain their behavior.

**Result**

- **Decision:** Agreed: same sampled/trapezoidal budget as old forcing, with the
  Alvelius-specific force-only production estimator including the quadratic term.
  Exact full-step forcing/viscous attribution remains out of scope for now.
- **Reasoning:** Match the existing diagnostic's level of approximation and output
  rather than introduce full RK-stage energy accounting or additional components.
- **Required changes and validation:** Implement the sampled production estimator
  and placement, check its force-only identity and normalization, retain spectral
  dissipation checks, verify trapezoidal totals with variable sampling intervals
  and accumulator restart behavior, and measure extra work/communication.
  Preserve old-method ground-truth comparisons before intentional solver changes.
  Follow N=32 smoke then required N=512 first-50-step checks. The user manually
  inspects statistics for final acceptance. Longer tests remain separate.
  Solver integration and validation are pending.
- **Date agreed:** 2026-11-05 (revised to match existing sampled statistics).

## 8. Configuration and validation scope

**Decisions to make**

- Final runtime method selector and method-specific configuration keys, required
  values, valid ranges and disabled-forcing behavior.
- Initial method choice, handling of existing configs and whether changes are
  permitted only at startup or also during a running simulation.
- Exact regression checks for the old method, analytic/invariant checks for the
  new method, and numerical tolerances for the integrated update.
- Test matrix: timing variants, restart modes, MPI/GPU layouts, host-staged and
  GPU-direct FFT communication.
- Length and acceptance criteria of a separate statistical stationarity/isotropy
  test, and the controlled performance comparison.

**Starting position for discussion**

Compile both implementations and choose the method explicitly at startup. Keep
negative damping as the default and retain its ground-truth regression.
Follow AGENTS.md: N=32 smoke before N=512 production checks, normally the first
50 steps, with affected outputs and restart equivalence checked as applicable.
Treat `gound_truth/run-55580608` as read-only. An Alvelius trajectory is not
expected to match a negative-damping trajectory; validate its intended properties
separately. Include actual two-GPU host-staged versus GPU-direct tests, since the
standalone partition tests shared one physical GPU. Longer statistical claims
need agreed criteria and adequate sampling beyond a short regression window.
Record Jannis's implementation and validation in `docs/jannis_implemented.md`.

**Discussion notes**

Configuration behavior agreed on 2026-11-05:

- Compile both methods and select at startup with forcing_method set to
  "negative_damping" or "alvelius". Negative damping remains the default for
  existing configs. No live configuration reload is required; changes take effect
  for a new invocation or an explicitly recorded changed restart experiment.
- Use shared energy_in, initially 1.0. Alvelius exposes k_max=2, k_peak=1.5,
  sigma=0.5 and forcing_seed (numeric or "RANDOM"), with fixed k_min=1.
  Phase shifts have a separate documented seed control and random stream.
  Document effective settings and resolved seeds, derived viscosity and RNG
  versions/counter mappings in provenance.
- Require finite energy_in>0 with the retained viscosity formula. Disable forcing
  through the existing enable flag while retaining viscosity derived from the
  positive energy_in setting. This supersedes the earlier request to use P=0
  to disable forcing and resolves the zero-input issue in points 2 and 3.
- Accept a deliberately changed energy_in on restart as a new experiment, warning
  about both old/new input power and old/new derived viscosity. Use the new
  configured viscosity consistently. Adapt the existing viscosity mismatch check
  only for this documented intentional change; malformed data and incompatible
  grid/layout/checkpoint formats remain fatal. Other forcing changes follow the
  warning/separate-output policy in point 5.

**Implementation and validation order agreed by the user**

1. Implement the forcing integration/configuration and required restart changes,
   initially preserving the existing repeated phase shifts and legacy symmetry
   behavior on the negative-damping path. Run N=32 smoke then N=512 first-50-step
   negative-damping regression with matching ground-truth input/settings, cadence,
   compile flags and rank/GPU layout against gound_truth/run-55580608. Establish
   that adding the forcing method has not changed the existing solver before
   introducing the symmetry behavior change. Do not feed the known invalid
   initial spectrum to Alvelius and call that a valid integration test.
2. Implement the direct symmetry repair and pre-first-timestep placement as a
   separate behavioral change. Run N=32 then N=512 first-50-step validation of
   repair and integrated Alvelius on valid initial fields, including relevant
   restart/timing and actual two-GPU host-staged/GPU-direct variants. Validate
   Alvelius using its own invariants and report intentional startup differences
   against legacy negative-damping ground truth. Keep source initial fields and
   stored ground truth read-only; never claim repaired-start trajectory equality
   with the old invalid-start reference.
3. Only after the forcing and symmetry stages pass their normal tests, implement
   counter-based timestep-varying phase shifts as a separate behavioral change.
   Repeat N=32 smoke then N=512 first-50-step checks, including continuous/resumed
   shift and solver comparisons. Attribute intentional trajectory changes to the
   changed phase shifts rather than claiming legacy trajectory equality.
4. Longer stationarity/isotropy and timestep-sensitivity tests will be planned
   individually afterwards. Do not automatically launch these or infer long-time
   statistical correctness from the smoke/50-step results. Exact RK-stage budget derivation
   remains out of scope; use sampled diagnostics under point 7.

For each initial stage, retain the required numerical comparisons and report the
observed differences, invariant checks, errors and test failures transparently.
The user will manually inspect the statistics and make the final acceptance
decision; no new automatic statistical acceptance thresholds are agreed here.
Do not describe a failing numerical check as passed or change the stored ground
truth to achieve agreement. Existing exact-format checks remain part of the
specified regression routine. Numerical protection thresholds still need an
implementation definition; they are distinct from manual statistical acceptance.

Keep commits limited to one behavioral change, and record configuration, commands,
compile flags, rank/GPU placement, comparisons, timing and remaining limitations
in docs/jannis_implemented.md. A completed build or prepared job is not a passed
numerical test. If required access/data is unavailable, report validation pending.

**Result**

- **Decision:** Agreed: configuration/defaults, positive energy_in with a separate
  forcing-enable flag, explicit changed-viscosity restart experiments, forcing
  implementation/tests before phase-shift implementation/tests, and separate
  later long tests. Preserve an uncontaminated old-forcing ground-truth check.
- **Reasoning:** Retain backward-compatible default behavior and establish whether
  forcing integration changes the old solver before introducing new phase-shift
  behavior or intentionally changing startup symmetry handling.
- **Required changes and validation:** Implement the agreed staged plan and all
  earlier points with the required N=32 then first-50-step N=512 checks. Report
  numerical comparisons for manual statistical inspection and acceptance; retain
  existing exact-format checks. Exact RK-stage accounting remains out of scope; use point-7 sampled estimates. Establish controlled region timings and timing overhead.
  Longer statistical acceptance criteria and durations remain follow-up work.
  All solver integration and integrated validation are pending; agreement of the
  design does not imply implemented or validated behavior.
- **Date agreed:** 2026-11-05.

## Decision history

Append a dated entry when a result is agreed or revised, so earlier reasoning is
not silently lost. Keep the relevant point and overview up to date.

| Date | Point | Decision or revision | Reason / reference |
|---|---|---|---|
| 2026-11-04 | All | Discussion document created; all eight points remain open | No integration choices have been agreed in this document |
| 2026-11-04 | 1 | Agree option 3: one full force realization per accepted timestep, fixed through RK stages | User selected option 3; stationarity prioritized; integration and validation pending |
| 2026-11-04 | 2 | Isotropic; initially match negative-damping band and target power; configurable parameters requested | Which four controls and initial Gaussian peak/width remain open |
| 2026-11-04 | 2 | Configure k_max, k_peak, sigma and P; fix k_min=1 | Explicit user selection; initial k_max=2 and P=1.0; initial peak/width still open |
| 2026-11-04 | 2 | Agree initial k_peak=1.5, sigma=0.5, shape-independent target power and explicit configuration validation; point 2 Agreed | User approved all three additions; solver implementation and validation pending |
| 2026-11-04 | 2, 3 | Retain existing viscosity formula; use shared energy_in for negative damping, Alvelius P and viscosity | Explicit user decision; supersedes separate P control and decoupling proposal; zero-input policy remains open under point 8 |
| 2026-11-04 | 4 | Replace imposeSymetry FFT round trip with direct Hermitian projection; apply before first timestep and retain periodic correction | Explicit user decision; lower cost expected, implementation and validation pending |
| 2026-11-04 | 5 | Agree numeric/RANDOM seed, restart continuation, warnings for changed experiments and reproducibility scope; no extra repair of valid full checkpoints | Explicit user decisions; RANDOM retains saved resolved seed on continuation; viscosity compatibility remains a separate constraint |
| 2026-11-04 | 5 | Add separate outputs and explicit old/new warnings for changed experiments; implement restart-reproducible varying phase shifts | User approved both additions; current phase shifts repeat due to per-call srand(1000); solver changes and validation pending |
| 2026-11-04 | 5 | Use counter-based generators for both forcing and random phase shifts, with separate streams | Explicit user selection; save seeds and counter/algorithm metadata for restart reproduction; implementation and validation pending |
| 2026-11-05 | 6 | Agree early validation, stable arithmetic, valid-degeneracy handling and clear whole-job failure for invalid data or meaningful unrepresentable forcing | User approved numerical-error policy; distinguish negligible tail underflow; remaining GPU integration choices and validation pending |
| 2026-11-05 | 6 | Agree remaining GPU application, stream ordering, status-check and timing choices; point 6 Agreed | Explicit user acceptance; exact integration placement delegated to implementation; numerical and performance validation pending |
| 2026-11-05 | 7 | Agree measured forcing/budget additions under existing budget flag and cadence; keep target energy_in in config/provenance only | Explicit user acceptance with no repeated target-power column; discrete derivation, implementation and validation pending |
| 2026-11-05 | 8 | Agree configuration policies and staged short tests: forcing first, then phase shifts; old-forcing ground-truth check before shift changes; long tests individually later | Explicit user acceptance; isolate intentional startup symmetry changes from preservation regression; implementation and validation pending |
| 2026-11-05 | 2, 3, 5-8 | Reconcile energy_in>0/enable flag and changed-viscosity policies; confirm old regression before symmetry change, then Alvelius tests, then phase shifts; defer budget derivation; manual statistical acceptance | Explicit user review instructions; timestep options and seed/default recommendations still to discuss |
| 2026-11-05 | 5 | Agree Philox defaults forcing_seed=1000, phase_shift_seed=2000, RANDOM support, legacy-metadata new experiments and accumulator continuation/reset policy | User accepted recommendations; timestep policy remains under discussion |
| 2026-11-05 | 1, 8 | Alvelius initially uses advective/viscous timestep limits only, CFL=0.5 reference; retain CFL/Cf for negative damping | User selected no forcing-specific Alvelius bound and explicitly requested documentation only, no code changes yet |
| 2026-11-05 | 7 | Replace exact RK-stage budget scope with existing sampled production/dissipation and trapezoidal totals; Alvelius production includes dt/2 times force squared | User requests the same approach as old forcing; no component production or every-step accumulation beyond existing cadence; implementation pending |
