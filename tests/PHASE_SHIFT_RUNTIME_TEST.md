# Phase-shift runtime validation

The new runtime selector is application.phase_shift.random, with a numeric or
RANDOM seed. This suite is separate from the existing user-authored
phase_shift_test.py / PHASE_SHIFT_TEST.md; those files are not modified.

Build phase_shift_core_test using HIT_BUILD_STATISTICS_TESTS=ON. It executes the
production host core, checks a Random123 known-answer vector, exact replay,
step/key high bits, [0,1) range and basic component distribution checks.

The JUPITER integration driver is validate_phase_shifts.py. Set
HIT_PHASE_TEST_ROOT to the prepared test directory and invoke with smoke (N32).
After the smoke checks pass, the driver automatically builds and runs production
(N512) in the same allocation. A passing smoke marker is mandatory before N512
build or execution. The driver uses three timing variants, pre-change native binaries,
existing native initial fields/templates and the read-only historical reference
copied from gound_truth/run-55580608 by the earlier correlation validation.
Deployment/build/job/rank/module scripts and executed configs/logs are retained
under runs/jupiter-phase-shifts-20261119 and its matching JUPITER scratch folder.

Both forcing methods test explicit repeated seed1000 versus absent controls and
pre-change native binaries, varying-mode exact replay, and split25+25 versus
continuous50 state and output equality. RANDOM-key restoration and repeated-mode
restart are checked separately. One/four-GPU runs require exact phase-sequence
agreement, without assuming exact cross-decomposition FFT trajectories. Timing
variants must preserve numerical output. All inherited output tolerances remain
unchanged. Additive phase metadata is the only checkpoint dataset absent in old
binaries. PDF conservation and an independent phase-aware SciPy inverse FFT
check the new shifted physical diagnostics. N32 also rejects malformed configs
and metadata and checks changed/legacy experiment warnings and custom repeats.

N512 repeated mode compares the first50 steps to historical scalar/budget/shell
outputs. Varying mode intentionally changes the trajectory: it is validated by
replay/restart/core/physical-reference checks, not false equality with the old
phase sequence. Previously accepted JUPITER historical-budget discrepancies are
reported explicitly alongside native exact comparisons, not hidden by relaxing
reference tolerances. Short tests do not establish removal of anisotropy.
