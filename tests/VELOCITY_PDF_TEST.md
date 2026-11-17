# Full-grid one-point velocity PDF validation

`velocity_pdf_test` (enabled by the existing `HIT_BUILD_STATISTICS_TESTS` CMake
option) uses the production CUDA backend and an independent CPU binary-search
reference. Run with one and four compute ranks after building for N=32; only
then repeat for N=512. It verifies exact 64-bit counts at every bin edge and
neighboring float, underflow/overflow, NaN/infinities, FFT-padding exclusion,
component separation, MPI slab coverage, and reset/reuse of persistent buffers.

`validate_velocity_pdf.py smoke|production` is the JUPITER integration and timing
driver used on 2026-11-16. Set `HIT_PDF_TEST_ROOT` to a prepared test directory
(default: script directory). The directory must contain the matching binaries
`build{32,512}-{on,gpu,off}/hitMPI`, the analytic fixture in `build{32,512}-on`,
and `rank-launch.sh`. The driver expects the dated sibling baseline binaries,
production input checkpoint/config, N32 initial fields/config, and read-only
historical ground-truth copy named in its first lines. Adjust those locations
for another account; do not modify the reference data. Run inside a Slurm
allocation, with four GH200 GPUs and four corresponding Grace CPU writers,
modules and rank-affinity variables configured as recorded in
`docs/jannis_implemented.md`. Never run GPU tests on the login node.

The smoke marker is required before production tests. Each case needs a fresh
output directory. Integration tests cover both forcing methods, explicit and
implicit disabled PDFs, enabled PDFs, all timing modes, independent cadence,
invalid configuration, exact native-platform state/probe comparisons, density
normalization and count conservation, scalar-moment bounds, and a split restart.
A phase-aware, double-precision SciPy inverse FFT independently checks a saved
snapshot against its PDF. Points sufficiently close to bin edges may change
classification because the solver uses a distributed float FFT; those changes
are bounded and reported, rather than claimed to be bit-identical.

Production regression comparisons use the first 50 steps. Historical JUPITER/
V100 differences are recorded separately from the required native-platform
feature comparisons, using the existing tolerances. Performance runs use three
alternating matched PDF on/off pairs of 1000 steps at cadence 100, additional
matched timing-build controls, and a dense cadence-one pair. Timing regions are
nested/overlapped and must not be added. Use the recorded maximum across compute
ranks and responsible rank, not rank-zero timings alone. No post-50 chaotic
trajectory comparison is used to reject the feature.

The dated working directory also retains the exact build/job/module/rank scripts,
source archive, configs, logs, SHA256 provenance, machine-readable comparisons,
and raw timing CSVs. See the implementation record for measured results and
limitations.

The immutable historical negative-damping setup uses legacy symmetry without
startup conjugate-pair projection. Its step-zero spectral variances do not bound
the physical C2R histogram's second moment; the driver explicitly records this
pre-existing discrepancy instead of accepting it in production Alvelius or later
samples. Native old/new scalar outputs remain exact. The historical budget's
previously accepted JUPITER/V100 derivative difference is also retained as a
strict-tolerance failure in the report; neither reference data nor existing
tolerances are changed. See the implementation record for values.
