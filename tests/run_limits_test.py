#!/usr/bin/env python3
"""Small real-solver regression for config limits, timestep clipping and restarts.
Run on a GPU allocation with the matching N=32 executable and U/V/W fixtures:
python3 tests/run_limits_test.py --exe build/hitMPI --inputs /path/to/fixtures
"""
import argparse
import csv
import json
import math
from pathlib import Path
import re
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("run-limit-tests"))
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    template = (Path(__file__).resolve().parents[1] / "run.conf").read_text()
    exe, inputs = args.exe.resolve(), args.inputs.resolve()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    reports = []

    def execute(name, end="10.0", steps="2", start=None, expected_steps=None,
                expected_time=None, invalid=False, ranks=None, cfl="0.5", nss="32", res="2.0", mismatch=False):
        folder = root / name
        folder.mkdir()
        config = template
        replacements = {"NSS": nss, "RES": res, "time": end, "max_steps": steps,
                        "forcing": "false", "stats_every": "1", "CFL": cfl}
        for key, value in replacements.items():
            pattern = r"(?m)^  " + key + r" = [^;]+;"
            config, count = re.subn(pattern, "  " + key + " = " + value + ";" if value is not None else "", config)
            assert count == 1
        for section in ("energy_spectrum", "energy_budget"):
            config = re.sub(r"(" + section + r":\s*\{\s*enabled = )true", r"\1false", config)
        config = config.replace("every = 30;", "every = 0;").replace("write_final = true;", "write_final = false;")
        for component in "UVW":
            config = config.replace("initial-conditions/ISO512" + component + ".00.000.h5", str(inputs / (component + ".h5")))
            config = config.replace("raw/fields/final/ISO512" + component + ".00.001.h5", "-")
        (folder / "run.conf").write_text(config)
        result = folder / "results/hit512"
        if start is not None:
            restart = result / "restart/timeCounter.out"
            restart.parent.mkdir(parents=True, exist_ok=True)
            restart.write_text(str(start[0]) + "\n" + format(start[1], ".17g") + "\n")
        process = subprocess.run(["mpirun", "--bind-to", "none", "--oversubscribe", "-np", str(ranks or args.ranks), str(exe)],
                                 cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=90)
        (folder / "solver.log").write_text(process.stdout)
        if invalid:
            assert process.returncode != 0, (name, "invalid run limits were accepted")
            assert "application." in process.stdout, (name, process.stdout)
            assert "Reading start files" not in process.stdout, (name, "input read before validation")
            assert "# Running on" not in process.stdout, (name, "GPU initialized before validation")
            assert not result.exists(), (name, "output created before validation")
            if mismatch:
                assert "ERROR: configuration does not match this executable" in process.stdout
                assert "application.NSS: configured=" in process.stdout and "compiled=32" in process.stdout
                assert "application.RES: configured=" in process.stdout and "compiled=2" in process.stdout
            reports.append({"case": name, "rejected": True})
            return
        assert process.returncode == 0, (name, process.stdout)
        count, final = (result / "restart/timeCounter.out").read_text().split()
        count, final = int(count), float(final)
        initial_count, initial_time = start if start is not None else (0, 0.0)
        assert count - initial_count == expected_steps, (name, count, result.stdout)
        assert math.isfinite(final) and final <= max(float(end), initial_time), (name, final)
        if expected_time is not None:
            assert final == expected_time, (name, final, expected_time)
        rows = list(csv.DictReader((result / "statistics/flow.csv").open()))
        assert len(rows) == expected_steps, (name, len(rows))
        for row in rows:
            assert float(row["dt"]) > 0
        if rows:
            actual_end = float(rows[-1]["time"]) + float(rows[-1]["dt"])
            assert math.isclose(actual_end, final, rel_tol=1e-7, abs_tol=1e-15), (name, actual_end, final)
        assert "nan sec" not in process.stdout.lower() and "inf sec" not in process.stdout.lower()
        reports.append({"case": name, "additional_steps": expected_steps, "final_step": count, "final_time": final})

    for name,nss,res in [("nss-mismatch","64","2.0"),("res-mismatch","32","3.0"),
                         ("both-mismatch","64","3.0"),("small-res-mismatch","32","2.00000001")]:
        execute(name,nss=nss,res=res,invalid=True,mismatch=True,ranks=2)
    for name,nss,res in [("missing-nss",None,"2.0"),("missing-res","32",None),
                         ("float-nss","32.0","2.0"),("string-res","32",'"2.0"'),
                         ("zero-nss","0","2.0"),("negative-nss","-32","2.0"),
                         ("zero-res","32","0.0"),("negative-res","32","-2.0")]:
        execute(name,nss=nss,res=res,invalid=True)
    execute("matching-integer-res",res="2",steps="0",expected_steps=0,expected_time=0.0)
    execute("steps-first", expected_steps=2)
    # Initial state is identical: each unclipped timestep must scale with CFL.
    execute("cfl-quarter", steps="1", expected_steps=1, cfl="0.25")
    execute("cfl-one-integer", steps="1", expected_steps=1, cfl="1")
    execute("cfl-quarter-two-ranks", steps="1", expected_steps=1, cfl="0.25", ranks=2)
    def first_dt(name):
        with (root / name / "results/hit512/statistics/flow.csv").open() as source:
            return float(next(csv.DictReader(source))["dt"])
    base_dt=first_dt("steps-first")
    assert math.isclose(first_dt("cfl-quarter"),base_dt/2,rel_tol=2e-6)
    assert math.isclose(first_dt("cfl-one-integer"),base_dt*2,rel_tol=2e-6)
    assert math.isclose(first_dt("cfl-quarter-two-ranks"),base_dt/2,rel_tol=2e-6)
    for name,value in [("missing-cfl",None),("zero-cfl","0.0"),("negative-cfl","-0.5"),
                       ("string-cfl",'"0.5"'),("bool-cfl","true"),("huge-cfl","1e100"),("tiny-cfl","1e-100")]:
        execute(name,invalid=True,cfl=value)
    first_rows = list(csv.DictReader((root / "steps-first/results/hit512/statistics/flow.csv").open()))
    intermediate_end = 1.5 * float(first_rows[0]["dt"])
    execute("time-after-full-step", end=format(intermediate_end,".17g"), steps="10", expected_steps=2, expected_time=intermediate_end)
    execute("configured-500-steps", end="100000.0", steps="500", expected_steps=500)
    execute("time-first", end="0.00001", steps="10", expected_steps=1, expected_time=0.00001)
    execute("zero-steps", steps="0", expected_steps=0, expected_time=0.0)
    execute("zero-time", end="0.0", expected_steps=0, expected_time=0.0)
    execute("restart-steps", start=(27, 0.125), expected_steps=2)
    execute("restart-time", end="0.12501", steps="10", start=(27, 0.125), expected_steps=1, expected_time=0.12501, ranks=2)
    execute("already-finished", end="0.125", start=(27, 0.125), expected_steps=0, expected_time=0.125)
    execute("past-end-time", end="0.125", start=(27, 0.2), expected_steps=0, expected_time=0.2)
    execute("integer-time", end="1", steps="0", expected_steps=0, expected_time=0.0)
    for name, end, steps in [("missing-steps", "1.0", None), ("missing-time", None, "2"),
                             ("negative-time", "-1.0", "2"), ("negative-steps", "1.0", "-1"),
                             ("wrong-time-type", '"1.0"', "2"), ("wrong-steps-type", "1.0", "2.0")]:
        execute(name, end=end, steps=steps, invalid=True)
    (root / "validation-summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    print("Run limit regressions passed:", len(reports), "cases")


if __name__ == "__main__":
    main()
