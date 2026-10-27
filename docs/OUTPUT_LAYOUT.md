# Proposed result file structure

The solver previously mixed diagnostic CSV files, probe data, restart metadata,
periodic snapshots, and final fields between `output/` and the working directory.
That makes a run difficult to archive, compare, or remove safely.

This branch introduces one optional `application.output.root`. Every configured
**output** path below it is kept relative and grouped by purpose. Input paths are
not rewritten.

```text
results/
└── hit512/                         # one self-contained simulation case
    ├── cfg/                        # reserved for copied run/job configuration
    ├── raw/
    │   ├── probes/
    │   │   └── probes.h5
    │   └── fields/
    │       ├── snapshots/
    │       │   └── hit.1024.<step>.h5
    │       └── final/
    │           ├── ISO512U.00.001.h5
    │           ├── ISO512V.00.001.h5
    │           └── ISO512W.00.001.h5
    ├── statistics/
    │   ├── flow.csv
    │   ├── energy_spectrum.csv
    │   └── energy_budget.csv
    ├── restart/
    │   └── timeCounter.out
    ├── plots/                      # reserved for post-processing
    └── logs/                       # reserved for launcher/scheduler logs
```

Only directories needed by enabled solver outputs are created. `cfg`, `plots`,
and `logs` are intentionally reserved for launch and analysis tooling rather
than being populated with empty placeholder files.

## Configuration

The supplied `run.conf` demonstrates the new layout:

```text
output: { root = "results/hit512"; };
statfile = "statistics/flow.csv";

snapshots:
{
  every = 30;
  write_final = true;
  directory = "raw/fields/snapshots";
};

restart: { counter_file = "restart/timeCounter.out"; };
```

The spectrum, budget, probe, and final-field paths use the same relative-path
rule. Missing parent directories are created automatically.

## Compatibility and scope

- If `application.output.root` is absent or empty, existing paths behave as
  before.
- Absolute output paths are never prefixed.
- The special final-field path `-` remains unchanged.
- `snapshots.directory` defaults to `.` for older configurations.
- `restart.counter_file` defaults to `timeCounter.out` for older configurations.
- Initial-condition paths remain relative to the process working directory and
  are never placed below the output root.
- This change only controls file paths and directory creation. It does not alter
  forcing, timestep selection, Runge--Kutta stages, FFTs, or statistics formulas.

## Suggested next iterations

1. Add a launcher that creates a unique case name and archives the exact config,
   Slurm script, executable hash, and Git revision below `cfg/` and `logs/`.
2. Replace the incomplete legacy combined snapshot format before treating
   `raw/fields/snapshots/` as restartable state.
3. Let comparison tools default their figures and manifests to the case's
   `plots/` directory.
4. Add a small machine-readable run manifest containing schema version, grid,
   MPI size, start/end step, and output checksums.

