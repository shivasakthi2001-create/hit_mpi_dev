#!/usr/bin/env python3
"""Validate dev reduced ICs and apply optional symmetry after reconstruction.

These outputs are fresh initial conditions (read.file), not continuation checkpoints.
The GPU solver or cpu_project_ic.py performs the initial crop-to-reduced projection.
"""
import argparse
import json
import math
import os
from pathlib import Path
import tempfile
import h5py
import numpy as np
from reflect_ic import (metrics, project, project_cubic, repair_hermitian_boundaries,
                        CUBIC_PLANES)


def unpack(dataset):
    raw = dataset[:]
    if raw.dtype.kind != 'f' or raw.shape[-1] % 2 or not np.isfinite(raw).all():
        raise ValueError('Expected finite floating-point packed coefficients')
    return (raw[..., ::2] + 1j * raw[..., 1::2]).astype(np.complex64)


def reconstruct(v, w, plane):
    n = v.shape[0]
    if n < 8 or n % 2 or v.shape != (n, n, n//2+1) or w.shape != v.shape or plane.shape != v.shape[1:]:
        raise ValueError('Expected even cubic R2C fields and a full u_kx0 plane')
    u = np.empty_like(v)
    u[0] = plane
    ky = np.arange(n, dtype=np.float32); ky[n//2:] -= n
    kz = np.arange(n//2+1, dtype=np.float32)
    # Float operations mirror dev recoverKernel; CUDA FMA can differ slightly.
    for x in range(1, n):
        kx = np.float32(x if x < n//2 else x-n)
        u[x] = (-ky[:, None]*v[x] - kz[None, :]*w[x])/kx
    return [u, v, w]


def read(path, reduced=True):
    with h5py.File(path, 'r') as h:
        required = ('v', 'w', 'u_kx0') if reduced else ('u', 'v', 'w')
        if not all(k in h for k in required) or (reduced and 'u' in h):
            raise ValueError('Unexpected full/reduced schema')
        v, w = unpack(h['v']), unpack(h['w'])
        if reduced:
            fields = reconstruct(v, w, unpack(h['u_kx0']))
        else:
            fields = [unpack(h['u']), v, w]
            if any(f.shape != v.shape for f in fields) or v.shape != (v.shape[0], v.shape[0], v.shape[0]//2+1):
                raise ValueError('Invalid full field dimensions')
        nu = float(h['nu'][()].reshape(-1)[0])
        if not math.isfinite(nu) or nu <= 0:
            raise ValueError('Invalid viscosity')
    return fields, nu


def check(fields, planes=()):
    if any(not np.isfinite(f).all() for f in fields):
        raise ValueError('Nonfinite reconstructed field')
    m = metrics(fields, planes)
    if m['relative_divergence'] > 1e-5 or m['hermitian_residual'] > 1e-5 or m['nyquist_max_abs'] != 0:
        raise ValueError('Invalid initialized field: '+json.dumps(m))
    return m


def differences(reference, actual):
    numerator = denominator = maximum = 0.0
    n = reference[0].shape[0]
    weights = np.ones(n//2+1); weights[1:-1] = 2
    for a, b in zip(reference, actual):
        if a.shape != b.shape: raise ValueError('Different field shapes')
        for x in range(n):
            delta = a[x].astype(np.complex128)-b[x]
            numerator += float(np.sum(weights*abs(delta)**2))
            denominator += float(np.sum(weights*abs(a[x].astype(np.complex128))**2))
            maximum = max(maximum, float(np.max(abs(delta))))
    return dict(relative_l2=math.sqrt(numerator/max(denominator, 1e-300)),
                max_coefficient_error=maximum,
                max_fourier_series_error=maximum/n**3)


def dump_json(path, report):
    with open(path, 'x', encoding='utf-8') as out:
        out.write(json.dumps(report, indent=2, allow_nan=False)+'\n')


def validate(full, reduced, report):
    a, nu_a = read(full, False)
    b, nu_b = read(reduced)
    if nu_a != nu_b: raise ValueError('Viscosity mismatch')
    ma, mb = check(a), check(b)
    delta = differences(a, b)
    if delta['relative_l2'] > 1e-6 or abs(mb['energy']-ma['energy']) > 1e-6*max(ma['energy'], 1e-300):
        raise ValueError('Reduced reconstruction differs excessively: '+str(delta))
    for path in (full, reduced):
        with h5py.File(path, 'r') as h:
            if float(h['time'][()].reshape(-1)[0]) != 0 or int(h['n_file'][()].reshape(-1)[0]) != 0:
                raise ValueError('Conversion must be a zero-step fresh initialization')
    result = dict(resolution=a[0].shape[0], full=str(Path(full).resolve()), reduced=str(Path(reduced).resolve()),
                  full_metrics=ma, reconstructed_metrics=mb, reconstruction_error=delta,
                  validation='CPU reconstruction; GPU reload/50-step regression still required')
    dump_json(report, result)
    return result


def write_dataset(h, name, f):
    # Slab writes avoid another volume-sized packed float temporary.
    shape = f.shape[:-1]+(2*f.shape[-1],)
    d = h.create_dataset(name, shape=shape, dtype='<f4')
    for x in range(f.shape[0]):
        slab = np.empty(f[x].shape[:-1]+(2*f[x].shape[-1],), np.float32)
        slab[..., ::2], slab[..., 1::2] = f[x].real, f[x].imag
        d[x] = slab


def symmetrise(source, output, symmetry, planes=(), normalisation='none'):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists() or output == source: raise FileExistsError(output)
    if symmetry not in ('planes', 'cubic'): raise ValueError('Select planes or cubic')
    if normalisation not in ('none', 'common'): raise ValueError('Unknown normalization')
    if symmetry == 'cubic':
        if planes: raise ValueError('Do not combine --planes with --symmetry cubic')
        selected = CUBIC_PLANES
    else:
        if not planes or len(set(planes)) != len(planes) or any(p not in ('x','y','z') for p in planes):
            raise ValueError('Specify distinct --planes x y z as appropriate')
        selected = list(planes)
    fields, nu = read(source)
    before = check(fields, selected)
    correction = repair_hermitian_boundaries(fields)
    if symmetry == 'cubic': project_cubic(fields)
    else: project(fields, selected)
    projected = check(fields, selected)
    if projected['energy'] > before['energy']*(1+1e-6): raise ValueError('Projection increased energy')
    factor = 1.0
    if normalisation == 'common':
        if projected['energy'] <= max(1e-300, before['energy']*1e-12):
            raise ValueError('Projected energy too small to rescale')
        factor = float(np.float32(math.sqrt(before['energy']/projected['energy'])))
        for f in fields: f *= np.float32(factor)
    after = check(fields, selected)
    # Validate what will actually be reconstructed, not just the full projection.
    restored = reconstruct(fields[1], fields[2], fields[0][0])
    saved_metrics = check(restored, selected)
    delta = differences(fields, restored)
    if delta['relative_l2'] > 1e-6: raise ValueError('Reduced symmetry reconstruction error')
    for m in (after, saved_metrics):
        if any(r['total'] > 1e-6 for r in m['reflection_residuals'].values()):
            raise ValueError('Symmetry does not survive reduced reconstruction')
    if normalisation == 'common' and abs(saved_metrics['energy']/before['energy']-1) > 1e-6:
        raise ValueError('Energy restoration failed')
    metadata = dict(source=str(source), symmetry=symmetry, planes=selected,
                    origin='first periodic grid point', normalisation=normalisation,
                    factor_a=factor, resolution=fields[0].shape[0],
                    energy_definition='total, R2C weighted / (2*N**6)',
                    hermitian_correction=correction, before=before,
                    projected=projected, after=after, reduced_reconstruction=saved_metrics,
                    reconstruction_error=delta, purpose='fresh IC; use read.file, not restart.from')
    del restored
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=output.name+'.', suffix='.tmp', dir=output.parent)
    os.close(fd)
    try:
        with h5py.File(tmp, 'w') as h:
            write_dataset(h, 'v', fields[1]); write_dataset(h, 'w', fields[2])
            write_dataset(h, 'u_kx0', fields[0][0])
            h['time'] = np.array([0.0], np.float64)
            h['nu'] = np.array([nu], np.float64)
            h['n_file'] = np.array([0], np.uint32)
            # Do not copy stale forcing, restart-clock or phase-history metadata.
            h.attrs['initial_condition_metadata'] = json.dumps(metadata, allow_nan=False)
        del fields
        reloaded, _ = read(tmp)
        disk_metrics = check(reloaded, selected)
        if any(r['total'] > 1e-6 for r in disk_metrics['reflection_residuals'].values()):
            raise ValueError('Saved-file symmetry check failed')
        # Exclusive publication: fails if output appeared meanwhile; same filesystem.
        os.link(tmp, output)
    finally:
        os.unlink(tmp)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    v = sub.add_parser('validate')
    v.add_argument('--full', required=True); v.add_argument('--reduced', required=True)
    v.add_argument('--report', required=True)
    s = sub.add_parser('symmetry')
    s.add_argument('--input', required=True); s.add_argument('--output', required=True)
    s.add_argument('--symmetry', choices=['planes','cubic'], required=True)
    s.add_argument('--planes', nargs='+', choices=['x','y','z'], default=[])
    s.add_argument('--normalisation', choices=['none','common'], default='none')
    a = p.parse_args()
    result = validate(a.full,a.reduced,a.report) if a.command == 'validate' else symmetrise(a.input,a.output,a.symmetry,a.planes,a.normalisation)
    print(json.dumps(result, indent=2, allow_nan=False))
    print('SUCCESS')


if __name__ == '__main__': main()
