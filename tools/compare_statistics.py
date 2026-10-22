#!/usr/bin/env python3

# How to use:
# 1. Install dependencies once: python -m pip install numpy matplotlib
# 2. Start interactive mode: python tools/compare_statistics.py
# 3. Enter one statistics CSV/.dat file path per prompt. Paths may contain spaces
#    and may be enclosed in quotes. After at least two files, submit a blank line.
# 4. Choose columns (e.g. tke mean_dissipation or min_u max_u), a group
#    (e.g. energy, velocity, length-scales, turnover, budget), or all.
# 5. After each set of plots, choose more statistics, enter list to see the
#    choices again, or enter no to exit.
# Outputs: overlay and difference plots (PNG/SVG), difference CSVs and a summary
# in statistics-comparison/plot-001, plot-002, etc., relative to your working
# directory. Use --output-dir PATH to choose another parent output folder.
# Command-line mode also works, for example:
#   python tools/compare_statistics.py run1.csv run2.csv --stats tke --labels A B
# Show all options: python tools/compare_statistics.py --help
# Requires Python 3.10 or newer.
"""Overlay and compare two or more HIT statistics CSV/.dat files.

Requires Python 3.10+, numpy and matplotlib. Run without file arguments for
an interactive file-selection and plotting loop. Examples:
  python tools/compare_statistics.py A.csv B.csv --stats tke mean_dissipation
  python tools/compare_statistics.py A.csv B.csv C.csv --energy --turnover --labels A B C
  python tools/compare_statistics.py A.csv B.csv --stats tke --difference-mode percent
  python tools/compare_statistics.py EA.csv EB.csv --x shell --spectrum-time last --spectra
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import re
import sys
import warnings

import numpy as np

GROUPS = {
    "energy": ("tke", "mean_dissipation", "power_input", "dissipation"),
    "velocity": ("mean_u", "mean_v", "mean_w", "variance_u", "variance_v", "variance_w", "max_speed", "u_rms", "min_u", "max_u", "min_v", "max_v", "min_w", "max_w"),
    "length_scales": ("kolmogorov_length", "taylor_length", "integral_length", "taylor_reynolds", "kmax_eta"),
    "turnover": ("integral_length", "turnover_time", "accumulated_turnovers"),
    "budget": ("tke", "power_input", "dissipation", "dk_dt", "budget_residual", "cumulative_input", "cumulative_dissipation", "cumulative_residual"),
    "spectra": ("energy", "energy_u", "energy_v", "energy_w"),
    "autocorrelation": ("R_u", "R_v", "R_w", "C_u_over_C0", "C_v_over_C0", "C_w_over_C0"),
}
TITLES = {
    "tke": "Turbulent kinetic energy", "mean_dissipation": "Mean dissipation rate",
    "u_rms": "Velocity RMS", "vorticity_rms": "Vorticity RMS", "max_speed": "Maximum speed",
    "dt": "Time step length", "integral_length": "Integral length scale",
    "turnover_time": "Eddy turnover time", "accumulated_turnovers": "Accumulated turnovers",
    "kolmogorov_length": "Kolmogorov length scale", "taylor_length": "Taylor microscale",
    "taylor_reynolds": "Taylor Reynolds number", "kmax_eta": "Small-scale resolution",
    "power_input": "Energy input rate", "dissipation": "Dissipation rate",
    "dk_dt": "Rate of change of kinetic energy", "budget_residual": "Interval energy-budget residual",
    "energy": "Total energy spectrum", "energy_u": "u-component energy spectrum",
    "energy_v": "v-component energy spectrum", "energy_w": "w-component energy spectrum",
}


@dataclass
class Run:
    path: Path
    label: str
    data: dict[str, np.ndarray]
    spectrum_time: float | None = None


def read_run(path, label, x_column="time", spectrum_time=None):
    """Read numeric CSV, preserving NaNs and rejecting duplicate/unsorted x."""
    header, records = None, []
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.reader(source), 1):
            if not row or all(not v.strip() for v in row) or row[0].lstrip().startswith("#"):
                continue
            if header is None:
                header = [name.strip() for name in row]
                if not all(header) or len(set(header)) != len(header):
                    raise ValueError(f"{path}: empty or duplicate column names")
                continue
            if len(row) != len(header):
                raise ValueError(f"{path}:{line}: expected {len(header)} columns, got {len(row)}")
            try:
                records.append([float(v) for v in row])
            except ValueError as error:
                raise ValueError(f"{path}:{line}: nonnumeric value") from error
    if header is None or not records:
        raise ValueError(f"{path}: no data rows")
    if x_column not in header:
        raise ValueError(f"{path}: no '{x_column}' column; a CSV header is required. Columns: {', '.join(header)}")
    matrix = np.asarray(records, dtype=float)
    if np.isinf(matrix).any():
        raise ValueError(f"{path}: infinite values (NaN is allowed for undefined statistics)")
    data = dict(zip(header, matrix.T))
    selected = None
    if spectrum_time is not None:
        if x_column != "shell" or "time" not in data:
            raise ValueError("--spectrum-time requires --x shell and a time column")
        if not np.isfinite(data["time"]).all():
            raise ValueError(f"{path}: nonfinite spectrum times")
        times = np.unique(data["time"])
        if spectrum_time == "last":
            selected = float(times[-1])
        else:
            try:
                requested = float(spectrum_time)
            except ValueError as error:
                raise ValueError("--spectrum-time must be a number or 'last'") from error
            if not np.isfinite(requested) or not times[0] <= requested <= times[-1]:
                raise ValueError(f"{path}: requested spectrum time outside [{times[0]:g}, {times[-1]:g}]")
            selected = float(times[np.argmin(np.abs(times - requested))])
        mask = data["time"] == selected
        data = {name: values[mask] for name, values in data.items()}
    x = data[x_column]
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: nonfinite {x_column} coordinates")
    if np.any(np.diff(x) <= 0):
        raise ValueError(f"{path}: '{x_column}' must increase strictly; duplicate/unsorted samples found. "
                         "For spectrum files use --x shell --spectrum-time last.")
    return Run(Path(path).resolve(), label, data, selected)


def select_statistics(runs, x, explicit=None, groups=(), use_all=False):
    common = set.intersection(*(set(run.data) for run in runs))
    excluded = {x, "time", "step", "shell", "time_pairs"}
    ordered = [name for name in runs[0].data if name in common and name not in excluded]
    requested = [name for value in (explicit or []) for name in value.split(",") if name]
    missing = [name for name in requested if name not in common]
    if missing:
        details = "; ".join(f"{name}: absent from {', '.join(r.label for r in runs if name not in r.data)}" for name in missing)
        raise ValueError(f"Cannot compare requested columns ({details})")
    if any(name in excluded for name in requested):
        raise ValueError("Coordinate/count columns cannot be selected as statistics")
    grouped = [name for group in groups for name in GROUPS[group]]
    if use_all or (not requested and not groups):
        selected = ordered
    else:
        selected = list(dict.fromkeys(requested + [name for name in grouped if name in common and name not in excluded]))
    if not selected:
        raise ValueError("No selected statistics are shared by all runs; use --list-stats")
    return selected, sorted(set(grouped) - common)


def aligned_difference(run, reference, statistic, x="time", alignment="linear", mode="signed",
                       zero_threshold=0.0, xmin=None, xmax=None):
    """Interpolate only within the shared range; retain undefined-data gaps."""
    a, b = run.data[x], reference.data[x]
    lo, hi = max(a[0], b[0]), min(a[-1], b[-1])
    if xmin is not None:
        lo = max(lo, xmin)
    if xmax is not None:
        hi = min(hi, xmax)
    if lo > hi:
        raise ValueError(f"{run.label} and {reference.label}: no overlapping {x} range; use --plots overlay")
    grid = np.intersect1d(a, b) if alignment == "exact" else np.unique(np.concatenate((a, b, [lo, hi])))
    grid = grid[(grid >= lo) & (grid <= hi)]
    if not len(grid):
        raise ValueError(f"{run.label} and {reference.label}: no exact shared coordinates; use --alignment linear")
    # Do not filter NaNs: that would interpolate across undefined intervals.
    value = np.interp(grid, a, run.data[statistic])
    baseline = np.interp(grid, b, reference.data[statistic])
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        delta = value - baseline
        if mode == "absolute":
            delta = np.abs(delta)
        elif mode in ("relative", "percent"):
            valid = np.isfinite(baseline) & (np.abs(baseline) > zero_threshold)
            delta = np.divide(delta, baseline, out=np.full_like(delta, np.nan), where=valid)
            if mode == "percent":
                delta *= 100
    delta[~np.isfinite(delta)] = np.nan
    return grid, value, baseline, delta


def comparison_pairs(count, reference, mode):
    if mode == "all":
        return [(later, earlier) for earlier, later in itertools.combinations(range(count), 2)]
    return [(i, reference) for i in range(count) if i != reference]


def parser():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("files", nargs="*", type=Path, help="statistics CSV/.dat files with column headers")
    cli.add_argument("--interactive", action="store_true", help="ask for files and repeatedly choose statistics; automatic when no files are supplied")
    cli.add_argument("--labels", nargs="+", help="one unique legend label per input file")
    cli.add_argument("-s", "--stats", nargs="+", help="column names separated by spaces or commas; default: all shared statistics")
    group = cli.add_argument_group("statistic selection (can be combined with --stats)")
    for name, columns in GROUPS.items():
        group.add_argument("--" + name.replace("_", "-"), action="store_true", help=", ".join(columns))
    group.add_argument("--all", action="store_true", help="select every shared statistic")
    cli.add_argument("--list-stats", action="store_true", help="list columns and exit without plotting")
    cli.add_argument("--reference", type=int, default=1, metavar="N", help="reference file number, starting at 1 (default: 1)")
    cli.add_argument("--pairs", choices=("reference", "all"), default="reference", help="compare to reference, or every pair")
    cli.add_argument("--plots", choices=("both", "overlay", "difference"), default="both")
    cli.add_argument("--difference-mode", choices=("signed", "absolute", "relative", "percent"), default="signed",
                     help="run-reference; its absolute value; (run-reference)/reference; or 100 times that ratio")
    cli.add_argument("--alignment", choices=("linear", "exact"), default="linear", help="interpolate within shared range, or use exact shared coordinates")
    cli.add_argument("--zero-threshold", type=float, default=0, help="mask relative/percent differences where abs(reference) <= this value")
    cli.add_argument("--x", default="time", help="x column (time, lag_time, shell, ...); default: time")
    cli.add_argument("--xmin", type=float)
    cli.add_argument("--xmax", type=float)
    cli.add_argument("--spectrum-time", help="with --x shell: nearest available time, or 'last'; selected times are reported")
    cli.add_argument("-o", "--output-dir", type=Path, default=Path("statistics-comparison"))
    cli.add_argument("--formats", nargs="+", choices=("png", "svg", "pdf"), default=["png", "svg"])
    cli.add_argument("--dpi", type=int, default=180)
    return cli


def run_comparison(args):
    if args.labels and len(args.labels) != len(args.files):
        raise ValueError("--labels must contain exactly one label per input file")
    if not 1 <= args.reference <= len(args.files):
        raise ValueError("--reference must be an input file number starting at 1")
    if args.dpi <= 0 or args.zero_threshold < 0 or not np.isfinite(args.zero_threshold):
        raise ValueError("--dpi must be positive; --zero-threshold must be finite and nonnegative")
    if any(v is not None and not np.isfinite(v) for v in (args.xmin, args.xmax)):
        raise ValueError("Axis limits must be finite")
    if args.xmin is not None and args.xmax is not None and args.xmin > args.xmax:
        raise ValueError("--xmin must not exceed --xmax")
    labels = args.labels or [f"Run {i + 1}: {p.stem}" for i, p in enumerate(args.files)]
    if len(set(labels)) != len(labels):
        raise ValueError("Run labels must be unique")
    runs = [read_run(p, label, args.x, args.spectrum_time) for p, label in zip(args.files, labels)]
    for run in runs:
        if run.spectrum_time is not None:
            print(f"{run.label}: selected spectrum at time {run.spectrum_time:.17g}")
    if args.list_stats:
        common = set.intersection(*(set(run.data) for run in runs))
        print("Shared columns: " + ", ".join(k for k in runs[0].data if k in common))
        for run in runs:
            print(run.label + ": " + ", ".join(run.data))
        return None
    if len(runs) < 2:
        raise ValueError("Provide at least two statistics files")
    selected, skipped = select_statistics(runs, args.x, args.stats,
        [name for name in GROUPS if getattr(args, name)], args.all)
    if skipped:
        warnings.warn("Group columns not shared by every run, omitted: " + ", ".join(skipped), stacklevel=2)
    pairs = comparison_pairs(len(runs), args.reference - 1, args.pairs)
    curves = {}
    if args.plots != "overlay":
        for stat in selected:
            curves[stat] = [(i, j, aligned_difference(runs[i], runs[j], stat, args.x, args.alignment,
                args.difference_mode, args.zero_threshold, args.xmin, args.xmax)) for i, j in pairs]
    planned = ["comparison_summary.json"]
    for number, stat in enumerate(selected, 1):
        safe = re.sub(r"[^A-Za-z0-9_-]", "_", stat)
        prefix = f"{number:02d}_{safe}"
        if args.plots != "difference":
            planned.extend(f"{prefix}_overlay.{extension}" for extension in args.formats)
        if args.plots != "overlay":
            planned.extend(f"{prefix}_difference.{extension}" for extension in args.formats)
            planned.append(f"{prefix}_differences.csv")
    if {run.path for run in runs} & {(args.output_dir / name).resolve() for name in planned}:
        raise ValueError("An output file would overwrite an input; choose another --output-dir")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25,
        "legend.frameon": False, "svg.fonttype": "none", "lines.linewidth": 1.7})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {"inputs": [{"file": str(r.path), "label": r.label, "samples": len(r.data[args.x]),
        "spectrum_time": r.spectrum_time} for r in runs], "statistics": selected, "omitted_group_columns": skipped,
        "x": args.x, "x_range": [args.xmin, args.xmax], "reference": labels[args.reference - 1],
        "pairs": args.pairs, "alignment": args.alignment, "difference_mode": args.difference_mode,
        "zero_threshold": args.zero_threshold, "difference_summaries": {}, "outputs": []}
    xlabel = {"time": "Simulation time", "lag_time": "Time lag", "shell": "Wavenumber shell"}.get(args.x, args.x)
    def legend(run):
        return run.label if run.spectrum_time is None else f"{run.label} (t={run.spectrum_time:g})"
    def stem(stat):
        return f"{selected.index(stat) + 1:02d}_" + re.sub(r"[^A-Za-z0-9_-]", "_", stat)
    def save(fig, ax, stat, kind):
        ax.set_xlabel(xlabel)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useOffset=False, useMathText=True)
        if args.xmin is not None or args.xmax is not None:
            ax.set_xlim(left=args.xmin, right=args.xmax)
        ax.legend(fontsize=9)
        for extension in dict.fromkeys(args.formats):
            destination = args.output_dir / f"{stem(stat)}_{kind}.{extension}"
            fig.savefig(destination, dpi=args.dpi)
            manifest["outputs"].append(str(destination.resolve()))
        plt.close(fig)
    line_styles = ("-", "--", "-.", ":")
    for stat in selected:
        title = TITLES.get(stat, stat.replace("_", " "))
        if args.plots != "difference":
            fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
            for index, run in enumerate(runs):
                x, y = run.data[args.x], run.data[stat]
                ax.plot(x, y, label=legend(run), linestyle=line_styles[index % len(line_styles)],
                        marker="." if len(x) == 1 else None)
            ax.set_title(title + " - run comparison")
            ax.set_ylabel(stat)
            save(fig, ax, stat, "overlay")
        if args.plots != "overlay":
            fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)
            ax.axhline(0, color="#777777", linewidth=.8)
            summaries = []
            destination = args.output_dir / f"{stem(stat)}_differences.csv"
            with destination.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["run", "reference", args.x, "run_value", "reference_value", "difference"])
                for index, (i, j, (grid, value, baseline, delta)) in enumerate(curves[stat]):
                    ax.plot(grid, delta, label=f"{legend(runs[i])} - {legend(runs[j])}",
                            linestyle=line_styles[index % len(line_styles)], marker="." if len(grid) == 1 else None)
                    finite = np.isfinite(delta)
                    if not finite.any():
                        warnings.warn(f"{stat}: {runs[i].label} - {runs[j].label}: no finite differences", stacklevel=2)
                    summaries.append({"run": runs[i].label, "reference": runs[j].label,
                        "finite_samples": int(finite.sum()), "masked_samples": int((~finite).sum()),
                        "maximum_absolute_difference": float(np.max(np.abs(delta[finite]))) if finite.any() else None})
                    writer.writerows((runs[i].label, runs[j].label, float(x), float(a), float(b), float(d))
                        for x, a, b, d in zip(grid, value, baseline, delta))
            manifest["difference_summaries"][stat] = summaries
            manifest["outputs"].append(str(destination.resolve()))
            ax.set_title(title + f" - {args.difference_mode} differences")
            ax.set_ylabel({"signed": "run - reference", "absolute": "|run - reference|",
                "relative": "(run - reference) / reference", "percent": "100 * (run - reference) / reference [%]"}[args.difference_mode])
            save(fig, ax, stat, "difference")
    (args.output_dir / "comparison_summary.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Compared {len(runs)} runs; statistics: {', '.join(selected)}")
    print(f"Saved plots and comparison data to {args.output_dir.resolve()}")
    return manifest


def interactive_comparison(args):
    """Collect paths once, then keep plotting selections until the user exits."""
    import copy
    import os

    print("Interactive statistics comparison. Enter 'no' to exit.")
    if not args.files:
        print("Enter one file path per line (quotes are optional).")
        print("After entering at least two files, press Enter on an empty line.")
        while True:
            answer = input(f"File {len(args.files) + 1}: ").strip()
            if answer.lower() in ("no", "n", "exit", "quit"):
                return
            if not answer:
                if len(args.files) >= 2:
                    break
                print("Please enter at least two statistics files.")
                continue
            if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in ("'", '"'):
                answer = answer[1:-1]
            path = Path(os.path.expandvars(answer)).expanduser()
            if path.resolve() in {p.resolve() for p in args.files}:
                print("That file is already selected; enter a different run.")
                continue
            try:
                read_run(path, path.stem, args.x, args.spectrum_time)
            except (OSError, ValueError) as error:
                print(f"Cannot use that file: {error}")
                continue
            args.files.append(path)
    if len(args.files) < 2:
        raise ValueError("Provide at least two statistics files")

    # Read once for the menu; run_comparison performs the usual full validation.
    runs = [read_run(p, p.stem, args.x, args.spectrum_time) for p in args.files]
    common = set.intersection(*(set(run.data) for run in runs)) - {args.x}
    columns = [name for name in runs[0].data if name in common]
    groups = [name for name, names in GROUPS.items() if common.intersection(names)]
    if not columns:
        raise ValueError("The selected files have no shared statistics")
    print("Selected files:")
    for i, path in enumerate(args.files, 1):
        print(f"  {i}: {path}")
    print("Available statistics: " + ", ".join(columns))
    print("Groups: " + ", ".join(name.replace("_", "-") for name in groups))
    print("Enter column names or groups separated by spaces/commas, or 'all'.")
    print("Enter 'list' to show the choices again, or 'no' to stop.")
    number = 1
    while True:
        answer = input("What would you like to plot? (or no): ").strip()
        if answer.lower() in ("no", "n", "exit", "quit"):
            return
        if answer.lower() in ("list", "help"):
            print("Available statistics: " + ", ".join(columns))
            print("Groups: " + ", ".join(name.replace("_", "-") for name in groups))
            continue
        if not answer:
            continue
        selection = copy.deepcopy(args)
        selection.stats = []
        selection.all = False
        selection.list_stats = False
        for name in GROUPS:
            setattr(selection, name, False)
        for token in re.split(r"[\s,]+", answer):
            key = token.lower().removeprefix("--").replace("-", "_")
            if key == "all":
                selection.all = True
            elif key in GROUPS:
                setattr(selection, key, True)
            else:
                selection.stats.append(token)
        # Separate folders preserve earlier plots, CSV differences and manifests.
        while (args.output_dir / f"plot-{number:03d}").exists():
            number += 1
        selection.output_dir = args.output_dir / f"plot-{number:03d}"
        try:
            run_comparison(selection)
        except (OSError, ValueError, ImportError) as error:
            print(f"Could not plot that selection: {error}")
            continue
        number += 1


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.interactive or not args.files:
            interactive_comparison(args)
        else:
            run_comparison(args)
    except (EOFError, KeyboardInterrupt):
        print("\nStopped.")
    except (OSError, ValueError, ImportError) as error:
        cli.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
