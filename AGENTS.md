# Repository instructions for coding agents

These instructions apply to the complete repository.

## Commit discipline

- Keep every commit limited to one behavioral change. Do not combine unrelated
  solver, I/O, configuration, build, documentation, or cleanup changes.
- Tests and documentation that directly explain or verify that behavior belong
  with the same change. If documentation must follow separately, use an
  immediately following documentation-only commit that names the behavioral
  commit it describes.
- Preserve unrelated user changes in the working tree. Before committing, inspect
  the staged diff and ensure it contains only the intended behavior and its tests
  or documentation.
- Use a concise imperative commit subject that describes the behavior, not the
  files edited.

## Implementation record

- Document each completed behavioral change for Jannis in
  `docs/jannis_implemented.md`, using its existing structure and level of detail.
  Keep `docs/paul_implemented.md` for Paul's work; do not append Jannis's work there.
- Record at least: the commit or commit subject, what changed, why it changed,
  relevant design decisions, validation performed, measured findings, and any
  remaining limitations or follow-up work.
- Distinguish implemented behavior from proposals and unverified performance
  expectations. Never describe a prepared job or successful compilation as a
  completed numerical validation.

## Configuration and compile options

- Do not add a selectable build behavior only as a source-level `#define`.
- Every new compile option must also be represented in the configuration used to
  build or run the case, documented there, and included in the recorded run
  provenance. CMake may translate that configuration choice into a compile
  definition, but the `#define` must not be the only user-visible control.
- Keep defaults backward compatible unless the requested behavior explicitly
  changes the default. Validate every supported setting independently.

## Timing and performance changes

- Preserve the optional timing framework and keep timing-disabled builds free of
  per-step instrumentation overhead.
- Assign new work to a specific timing region. Separate GPU kernels, local FFTs,
  transpose kernels, D2H, MPI, H2D, diagnostics, checkpoint capture, checkpoint
  network transfer, and checkpoint disk activity rather than hiding them in one
  aggregate timer.
- Use asynchronous CUDA events for GPU work. Do not add a device synchronization
  solely to read a timer inside the timestep.
- Reduce timing results across the compute communicator and report the maximum
  time and responsible rank. Rank-zero-local measurements alone are insufficient.
- Benchmark timing changes with identical configuration, compile flags, rank/GPU
  placement, and output cadence. Report timing-on overhead as well as measured
  region times, and remember that overlapped regions are not additive.

## Required validation order

For every solver-affecting change, including MPI, CUDA, FFT, diagnostics,
checkpoint, file-format, timing, and compile-flag changes, validate in this order:

1. Run a small `N=32` smoke test first. Confirm that the relevant build variants
   compile, the job completes, expected outputs exist, and there are no CUDA,
   MPI, HDF5, or configuration errors.
2. Only after the `N=32` test passes, run the `N=512` case using the current
   production configuration and compare it with the stored ground truth under
   `gound_truth/run-55580608`.
3. Unless the task explicitly requests another interval, compare only the first
   50 timesteps. Do not use later divergence to reject a change when the requested
   regression window is the first 50 steps.
4. Compare the pointwise scalar statistics and every other output affected by the
   change. For restart or storage changes, also compare continuous versus resumed
   state. For exact formats, require exact equality where the existing tests do;
   for intentionally approximate formats, report the maximum observed error and
   the tolerance used.
5. Record the commands, configuration, compile flags, rank/GPU layout, ground-
   truth source, and comparison result in `docs/jannis_implemented.md`.

Do not skip directly to `N=512`. Do not claim a change is correct, complete, or
ready to commit when either required validation stage has not passed. If cluster
access or required data is unavailable, report validation as pending and state
the blocker explicitly.

Treat the files in `gound_truth/` as read-only regression data. Do not regenerate,
replace, or normalize them as part of ordinary feature work.
