#!/usr/bin/env python3
"""Verify that a checkpointed RK3 run resumes bit-for-bit.

Run on a GPU allocation with an N=32 executable:
python3 tests/checkpoint_restart_test.py --exe build/hitMPI --ranks 2
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess


def same_hdf5_contents(left, right):
    tool = shutil.which("h5diff")
    if not tool:
        raise RuntimeError("h5diff is required to compare checkpoint datasets")
    comparison = subprocess.run([tool, "-q", str(left), str(right)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert comparison.returncode == 0, comparison.stdout


def close_hdf5_contents(left, right, absolute_tolerance):
    tool = shutil.which("h5diff")
    comparison = subprocess.run([tool, "-d", str(absolute_tolerance), str(left), str(right)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert comparison.returncode == 0, comparison.stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoint-restart-test"))
    parser.add_argument("--ranks", type=int, default=2)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[1]
    template = (repo / "run.conf").read_text()
    exe = args.exe.resolve()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)

    def run(name, steps, restart="", initial="-", legacy_inputs=None,
            reduced_checkpoints=False, reduced_final=False):
        folder = root / name
        folder.mkdir()
        result = folder / "result"
        config = template
        values = {"NSS": "32", "RES": "2.0", "time": "1000.0", "max_steps": str(steps),
                  "forcing": "false", "stats_every": "0"}
        for key, value in values.items():
            config, count = re.subn(r"(?m)^  " + key + r" = [^;]+;", f"  {key} = {value};", config)
            assert count == 1, key
        config = re.sub(r'root = "[^"]*";', 'root = "' + result.as_posix() + '";', config)
        config = config.replace("every = 100;", "every = 2;")
        config = re.sub(r"(checkpoints:\s*\{.*?reduced = )false", r"\1" + str(reduced_checkpoints).lower(),
                        config, count=1, flags=re.DOTALL)
        config = re.sub(r"(write:\s*\{.*?reduced = )false", r"\1" + str(reduced_final).lower(),
                        config, count=1, flags=re.DOTALL)
        config = re.sub(r'(energy_spectrum:\s*\{\s*enabled = )true', r'\1false', config)
        config = re.sub(r'(energy_budget:\s*\{\s*enabled = )true', r'\1false', config)
        config = re.sub(r'(probes:\s*\{\s*enabled = )true', r'\1false', config)
        restart_value = Path(restart).as_posix() if restart else ""
        config = config.replace('from = "";', 'from = "' + restart_value + '";')
        if legacy_inputs:
            legacy = ('file = "";\n    U = "' + legacy_inputs[0].as_posix() +
                      '";\n    V = "' + legacy_inputs[1].as_posix() +
                      '";\n    W = "' + legacy_inputs[2].as_posix() + '";')
            config, count = re.subn(r'(read:\s*\{\s*(?:#[^\n]*\n\s*)*)file = "[^"]*";', r'\1' + legacy,
                                    config, count=1)
        else:
            replacement = r'\1file = "' + Path(initial).as_posix() + '";'
            config, count = re.subn(r'(read:\s*\{\s*(?:#[^\n]*\n\s*)*)file = "[^"]*";', replacement,
                                    config, count=1)
        assert count == 1, "read.file"
        (folder / "run.conf").write_text(config)
        process = subprocess.run(
            ["mpirun", "--bind-to", "none", "--oversubscribe", "-np", str(args.ranks), str(exe)],
            cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120)
        (folder / "solver.log").write_text(process.stdout)
        assert process.returncode == 0, process.stdout
        return result

    # Generate the random dummy field only once, then give both paths the same
    # step-zero state. This keeps the regression independent of LFS fixtures.
    seed = run("seed", 0)
    seed_checkpoint = seed / "raw/checkpoints/checkpoint.00000000.h5"
    assert seed_checkpoint.is_file(), seed_checkpoint

    # The same initial state must follow the same path through combined-file and
    # legacy three-file startup. Build legacy fixtures directly from velocity.h5.
    seed_velocity = seed / "raw/fields/final/velocity.h5"
    legacy_dir = root / "legacy-input"
    legacy_dir.mkdir()
    legacy = []
    h5copy = shutil.which("h5copy")
    if not h5copy:
        raise RuntimeError("h5copy is required to create legacy input fixtures")
    for name in "uvw":
        path = legacy_dir / f"{name}.h5"
        subprocess.run([h5copy, "-i", str(seed_velocity), "-o", str(path),
                        "-s", f"/{name}", "-d", "/u"], check=True)
        legacy.append(path)
    combined_initial = run("combined-initial", 2, initial=seed_velocity)
    legacy_initial = run("legacy-initial", 2, legacy_inputs=legacy)
    same_hdf5_contents(combined_initial / "raw/fields/final/velocity.h5",
                       legacy_initial / "raw/fields/final/velocity.h5")

    # A reduced initial file is safe only after the full field has passed
    # through startup dealiasing/projection. The solver then reconstructs U
    # before applying the idempotent startup operations again.
    reduced_source = run("reduced-initial-source", 0, initial=seed_velocity,
                         reduced_final=True)
    reduced_initial_file = reduced_source / "raw/fields/final/velocity.h5"
    assert reduced_initial_file.stat().st_size < 0.8 * seed_velocity.stat().st_size
    reduced_initial = run("reduced-initial", 2, initial=reduced_initial_file)
    close_hdf5_contents(combined_initial / "raw/fields/final/velocity.h5",
                        reduced_initial / "raw/fields/final/velocity.h5", 1e-6)

    continuous = run("continuous", 4, seed_checkpoint)
    first = run("split-1", 2, seed_checkpoint)
    checkpoint = first / "raw/checkpoints/checkpoint.00000002.h5"
    assert checkpoint.is_file(), checkpoint
    resumed = run("split-2", 2, checkpoint)

    comparisons = [Path("raw/checkpoints/checkpoint.00000004.h5"),
                   Path("raw/fields/final/velocity.h5")]
    for relative in comparisons:
        left, right = continuous / relative, resumed / relative
        assert left.is_file() and right.is_file(), relative
        same_hdf5_contents(left, right)

    # Reduced state is intentionally approximate but must remain close, be
    # smaller, and transparently resume through restart.from.
    reduced_first = run("reduced-1", 2, seed_checkpoint,
                        reduced_checkpoints=True, reduced_final=True)
    reduced_checkpoint = reduced_first / "raw/checkpoints/checkpoint.00000002.reduced.h5"
    full_checkpoint = first / "raw/checkpoints/checkpoint.00000002.h5"
    assert reduced_checkpoint.stat().st_size < 0.8 * full_checkpoint.stat().st_size
    listing = subprocess.run(["h5ls", str(reduced_checkpoint)], check=True,
                             stdout=subprocess.PIPE, text=True).stdout
    assert "u_kx0" in listing and "v" in listing and "w" in listing
    assert "u                    Dataset" not in listing
    reduced_resumed = run("reduced-2", 2, reduced_checkpoint)
    close_hdf5_contents(continuous / "raw/fields/final/velocity.h5",
                        reduced_resumed / "raw/fields/final/velocity.h5", 1e-6)
    assert not list((resumed / "raw/checkpoints").glob("*.tmp"))
    print("Combined/legacy input and checkpoint restart equivalence passed:",
          len(comparisons) + 3, "files (including reduced initial and warm restart)")


if __name__ == "__main__":
    main()
