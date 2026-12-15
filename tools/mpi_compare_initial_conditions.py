#!/usr/bin/env python3
"""MPI initial-condition comparison with legacy source/crop figures.

Reads the source triplet and one prepared reduced file. Full physical fields
exist only transiently in rank memory for PDFs; no U/V/W files are written.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

import h5py
import numpy as np

from mpi_prepare_ic import communicator
from plot_initial_conditions import (Field, analyze_component, vector_checks,
                                     mapping_comparison, plot_all, csv_write)


def run(args, comm, mpi):
    if args.bins < 2 or args.workers < 1 or args.max_gib_per_rank <= 0:
        raise ValueError('Invalid analysis options')
    source = [Path(p).resolve() for p in args.source]
    reduced = Path(args.reduced).resolve()
    original = Field(source, 'Original source')
    target = Field([reduced], 'Projected reduced')
    if args.source_n != original.n or args.target_n != target.n:
        raise ValueError('Declared source/target resolution does not match files')
    lowpass = Field(source, 'Low-pass reference', target.n)
    if original.n ** 3 * 20 / 2**30 > args.max_gib_per_rank:
        raise MemoryError('Source IFFT may exceed per-rank memory budget; request more memory')
    if not np.isfinite(target.nu) or target.nu <= 0:
        raise ValueError('Reduced file has invalid viscosity')
    actual = [original, lowpass, target]
    out = Path(args.output).resolve()
    if comm.rank == 0:
        if out.exists():
            raise FileExistsError('Use a new analysis directory')
        out.mkdir(parents=True)
    comm.Barrier()
    reports = []
    for field in actual:
        local = []
        for c in range(3):
            if c % comm.size == comm.rank:
                print(f'Rank {comm.rank}: {field.label} {"uvw"[c]}', flush=True)
                local.append((c, analyze_component(field.component(c), args.bins, args.workers, args.length)))
        check_rank = 3 if comm.size >= 4 else 0
        vector = vector_checks(field, args.length) if comm.rank == check_rank else None
        gathered = comm.gather(local, root=0) if mpi else [local]
        vector = comm.bcast(vector, root=check_rank) if mpi else vector
        if comm.rank == 0:
            parts = [None] * 3
            for group in gathered:
                for c, result in group:
                    parts[c] = result
            if any(part is None for part in parts):
                raise RuntimeError('Missing component analysis')
            reports.append(dict(label=field.label, n=field.n, parts=parts, vector=vector))
        comm.Barrier()
    if comm.rank == 0:
        # The exact raw spectral crop equals the low-pass source reference.
        raw = copy.copy(reports[1]); raw['label'] = 'Raw spectral resize'
        cases = [reports[0], reports[1], raw, reports[2]]
        checks = mapping_comparison(lowpass, target)
        csv_write(out/'lowpass_vs_reduced_modes.csv',
                  ['component', 'relative_l2', 'maximum_fourier_series_error'], checks)
        images = plot_all(cases, out, args.bins, args.length, target.nu)
        metadata = dict(status='complete', source_n=original.n, target_n=target.n,
                        sources=[str(p) for p in source], reduced=str(reduced),
                        bins=args.bins, ranks=comm.size, figures=images,
                        raw_resize='analytical low-pass source; no raw U/V/W files saved',
                        comparison='Projected reduced can differ from raw resize because of dealiasing and solenoidal projection',
                        physical_fields='temporary rank memory only; never saved')
        (out/'analysis_complete.json').write_text(json.dumps(metadata, indent=2)+'\n')
        print(f'SUCCESS: {len(images)} legacy comparison figures in {out}', flush=True)
    comm.Barrier()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-n', type=int, required=True)
    p.add_argument('--target-n', type=int, required=True)
    p.add_argument('--source', nargs=3, required=True, metavar=('U','V','W'))
    p.add_argument('--reduced', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--bins', type=int, default=100)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--length', type=float, default=2*np.pi)
    p.add_argument('--max-gib-per-rank', type=float, default=24)
    p.add_argument('--serial', action='store_true')
    return p


if __name__ == '__main__':
    args = parser().parse_args()
    comm, mpi = communicator(args.serial)
    try:
        run(args, comm, mpi)
    except Exception as exc:
        print(f'ERROR rank {comm.rank}: {exc}', file=sys.stderr, flush=True)
        if mpi and comm.size > 1:
            comm.Abort(1)
        raise
