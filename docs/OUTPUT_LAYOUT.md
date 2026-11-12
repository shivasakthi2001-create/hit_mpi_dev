# Proposed result file structure

The solver previously mixed diagnostic CSV files, probe data, restart metadata,
restart checkpoints, and final fields between `output/` and the working directory.
That makes a run difficult to archive, compare, or remove safely.

This branch introduces one optional `application.output.root`. Every configured
**output** path below it is kept relative and grouped by purpose. Input paths are
not rewritten.

```text
results/
└── hit512/                         # one self-contained simulation case
    ├── cfg/                        # reserved for copied run/job configuration
    ├── raw/
    │   ├── checkpoints/
    │   │   ├── checkpoint.00000100.h5
    │   │   └── checkpoint.00000200.h5
    │   ├── probes/
    │   │   └── probes.h5
    │   └── fields/
    │       └── final/
    │           └── velocity.h5       # datasets: u, v, w, time, nu, n_file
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

checkpoints:
{
  reduced = false;
  every = 100;
  write_final = true;
  directory = "raw/checkpoints";
};

restart:
{
  from = "";
  counter_file = "restart/timeCounter.out";
};

write:
{
  reduced = false;
  file = "raw/fields/final/velocity.h5";
};

read:
{
  file = "initial-conditions/ISO512.00.000.h5";
};
```

The spectrum, budget, probe, and final-field paths use the same relative-path
rule. Missing parent directories are created automatically.

## Compatibility and scope

- If `application.output.root` is absent or empty, existing paths behave as
  before.
- Absolute output paths are never prefixed.
- The special final-field path `-` disables final-field writing.
- Older configurations with `write.U`, `write.V`, and `write.W` remain supported
  when `write.file` is absent.
- The old `snapshots` group is accepted as a compatibility alias, but new
  configurations should use `checkpoints`.
- `checkpoints.directory` defaults to `.` when neither group is present.
- `restart.counter_file` defaults to `timeCounter.out` for older configurations.
- Initial-condition paths remain relative to the process working directory and
  are never placed below the output root.
- `read.file` contains `u`, `v`, and `w` in one HDF5 file. Older configurations
  with `read.U`, `read.V`, and `read.W` remain supported when `read.file` is absent.
- Checkpoint/resume changes only startup and field I/O. It does not alter
  forcing, timestep selection, Runge--Kutta stages, FFTs, or statistics formulas.

## Pause and resume

Each completed checkpoint is one HDF5 file containing the complete Fourier-space
`u`, `v`, and `w` fields plus the exact simulation time, step, and viscosity.
Files are first written with a `.tmp` suffix and renamed only after HDF5 closes,
so an interrupted write is never presented as a resumable checkpoint.

To pause a run, wait until the completed `.h5` checkpoint appears and then cancel
the job, or let its current scheduler allocation end. The most recent `.h5` file
is the recovery point; work after that checkpoint is intentionally repeated.

For the continuation, copy `run.conf` into a new job directory, keep the same
compiled `NSS` and `RES`, and set:

```text
application:
{
  output: { root = "results/hit512"; }; # inside the new segment-002 job directory
  max_steps = 500;  # additional steps in this job
  time = 0.2;       # absolute simulation end time
  restart:
  {
    from = "/absolute/path/to/checkpoint.00000500.h5";
    counter_file = "restart/timeCounter.out";
  };
};
```

`restart.from` is resolved relative to the job's working directory unless it is
absolute. When it is empty, the solver starts from the configured `read.U/V/W`.
Use a fresh job/output directory for every continuation segment: scalar CSV and
probes can append, but spectrum and budget files deliberately reject an existing
path, and their accumulated diagnostic histories are not solver checkpoint state.
`counter_file` is a small end-of-job status record; it is not sufficient restart
state and is never used instead of `restart.from`.

### Reduced warm-restart/archive format

Set `checkpoints.reduced = true` to store full `v` and `w` datasets plus only
the `u_kx0` plane. On restart, the solver reconstructs all `kx != 0` values with
`u = -(ky*v + kz*w)/kx`; the stored plane supplies modes where division by kx
is impossible. Reduced checkpoint names end in `.reduced.h5` and are detected
automatically by `restart.from`.

Set `write.reduced = true` to use the same representation for the configured
final archive. At N=512 this is approximately 1.079 GB instead of 1.617 GB.
This format is deliberately opt-in and approximate: current projected fields
reconstruct with small floating-point error, so use full files for ground truth,
bitwise comparisons, and authoritative restarts.

`read.file` detects the same reduced layout automatically. A reduced initial
condition must be created by first loading the full field and applying the
solver's normal dealiasing and Fourier projection, then writing `v`, `w`, and
`u_kx0`. Dropping U from the raw ISO512 input is not equivalent: after startup
projection it changes the velocity L2 norm by 62.7% and removes about half of
the energy. The repository's `ISO512.00.000.projected-reduced.h5` was produced
by a zero-timestep solver run so it represents the normal initialized state.

### Lichtenberg, two GPUs

Build once, create a directory for the first job, and submit from the repository:

```sh
mkdir -p /work/scratch/$USER/hit512/segment-001
cp run.conf /work/scratch/$USER/hit512/segment-001/run.conf
sbatch \
  --chdir=/work/scratch/$USER/hit512/segment-001 \
  --export=ALL,HIT_EXECUTABLE=$PWD/build/hitMPI \
  scripts/lichtenberg-2gpu.slurm
```

To pause it, run `scancel JOB_ID`. Do not use a remaining `.tmp` file; select the
newest `checkpoint.*.h5`. For the next job, create `segment-002`, copy and edit
its `run.conf`, give it a new `output.root`, and set `restart.from` to the absolute
checkpoint path from segment 001. Submit it with the same command after changing
`--chdir` to segment 002. The Slurm template requests two V100 GPUs; its account,
partition, time, and memory directives can be overridden with normal `sbatch`
options.

### Dedicated checkpoint writer

The checked-in `run.conf` uses nonblocking CUDA-aware MPI for FFT exchanges.
Both Slurm templates launch one compute rank per GPU and one shared host
checkpoint writer. On JUPITER, submit from the job directory with `run.conf`
and point `HIT_EXECUTABLE` at the JUPITER build:

```sh
sbatch --account=YOUR_ACCOUNT \
  --export=ALL,HIT_EXECUTABLE=/absolute/path/to/hitMPI \
  /absolute/path/to/scripts/jupiter-4gpu.slurm
```

The last rank receives each checkpoint and writes the single HDF5 file.
The JUPITER template hides GPUs from the writer and uses host UCX transports
for that rank. The writer uses serial HDF5 for the shared file.
Each compute rank owns one pinned snapshot buffer and at most one checkpoint is
in flight. When another checkpoint is due, the solver waits for the preceding
write before reusing that buffer. This bounds memory use and prevents an
unbounded queue while allowing computation to overlap the current disk write.
The writer also uses one component-sized receive/write buffer rather than
holding another complete `u`/`v`/`w` state.

For a topology with local writers assigned to each compute/GPU rank, set the
number of I/O ranks to a positive multiple of the number of compute ranks. One
writer per GPU in a two-GPU test therefore uses:

```sh
sbatch \
  --ntasks=4 \
  --chdir=/work/scratch/$USER/hit512/segment-001 \
  --export=ALL,HIT_EXECUTABLE=$PWD/build/hitMPI,HIT_IO_RANKS=2 \
  scripts/lichtenberg-2gpu.slurm
```

World ranks 0 and 1 are compute ranks; ranks 2 and 3 are their respective
writers. On JUPITER, use `--ntasks=8` and `HIT_IO_RANKS=4` for the equivalent
one-writer-per-GPU layout on four GPUs.
The more general mapping remains available for future postprocessing work. For
two post ranks per GPU, use six tasks and four I/O ranks:

```sh
sbatch \
  --ntasks=6 \
  --chdir=/work/scratch/$USER/hit512/segment-001 \
  --export=ALL,HIT_EXECUTABLE=$PWD/build/hitMPI,HIT_IO_RANKS=4 \
  scripts/lichtenberg-2gpu.slurm
```

Ranks 2 and 3 then belong to compute rank 0, and ranks 4 and 5 belong to compute
rank 1. Each compute rank divides its local x slab evenly among its post ranks,
which receive only their shard. All post ranks use their I/O communicator and
parallel HDF5 hyperslabs to retain the single-file checkpoint format. The
number of post ranks per compute rank may not exceed that compute rank's local
x extent. This mode requires a parallel HDF5 build, as on Lichtenberg and the
intended Juelich GPU deployment. Rank placement should keep every compute rank
and its assigned post ranks in the same node/GPU affinity group when the target
launcher supports it.

To use synchronous checkpoints with a template, set `HIT_IO_RANKS=0` and set
`--ntasks` to the GPU count. A direct `mpirun` or `srun` invocation also uses
synchronous checkpoints when `HIT_IO_RANKS` is unset. For MPI builds without
CUDA support, set `pipeline=false` and `transfer="host_staged"` in `run.conf`.
Final result output is synchronous in every writer layout.

## Suggested next iterations

1. Add a launcher that creates a unique case name and archives the exact config,
   Slurm script, executable hash, and Git revision below `cfg/` and `logs/`.
2. Add a small launcher that creates continuation segment directories and fills
   in `restart.from` from the newest complete checkpoint.
3. Let comparison tools default their figures and manifests to the case's
   `plots/` directory.
4. Add a small machine-readable run manifest containing schema version, grid,
   MPI size, start/end step, and output checksums.

