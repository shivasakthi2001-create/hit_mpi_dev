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

    def run(name, steps, restart=""):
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
        config = re.sub(r'(energy_spectrum:\s*\{\s*enabled = )true', r'\1false', config)
        config = re.sub(r'(energy_budget:\s*\{\s*enabled = )true', r'\1false', config)
        config = re.sub(r'(probes:\s*\{\s*enabled = )true', r'\1false', config)
        restart_value = Path(restart).as_posix() if restart else ""
        config = config.replace('from = "";', 'from = "' + restart_value + '";')
        for component in "UVW":
            config = config.replace(f"initial-conditions/ISO512{component}.00.000.h5", "-")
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
    continuous = run("continuous", 4, seed_checkpoint)
    first = run("split-1", 2, seed_checkpoint)
    checkpoint = first / "raw/checkpoints/checkpoint.00000002.h5"
    assert checkpoint.is_file(), checkpoint
    resumed = run("split-2", 2, checkpoint)

    comparisons = [Path("raw/checkpoints/checkpoint.00000004.h5")]
    comparisons += [Path(f"raw/fields/final/ISO512{component}.00.001.h5") for component in "UVW"]
    for relative in comparisons:
        left, right = continuous / relative, resumed / relative
        assert left.is_file() and right.is_file(), relative
        same_hdf5_contents(left, right)
    assert not list((resumed / "raw/checkpoints").glob("*.tmp"))
    print("Checkpoint restart matches uninterrupted four-step run:", len(comparisons), "files")


if __name__ == "__main__":
    main()
