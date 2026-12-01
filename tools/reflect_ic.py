#!/usr/bin/env python3
"""Reflect unnormalized spectral HIT initial conditions; never transform input in place.
Requires numpy and h5py. Dataset /u has C-order [kx,ky,2*kz(real,imag)].
"""
import argparse
import json
import itertools
from pathlib import Path
import numpy as np
import h5py


def read_field(path):
    with h5py.File(path, 'r') as f:
        raw = f['u'][:]
    n = raw.shape[0]
    if n < 4 or n % 2 or raw.shape != (n, n, n + 2):
        raise ValueError(f'{path}: expected even cubic spectral R2C layout')
    if raw.dtype.kind != 'f' or not np.isfinite(raw).all():
        raise ValueError(f'{path}: invalid floating-point coefficients')
    result = np.empty((n, n, n//2+1), dtype=np.complex64)
    result.real = raw[..., 0::2]
    result.imag = raw[..., 1::2]
    return result


def reflected_slab(f, plane, x, component):
    n = f.shape[0]
    rev = (-np.arange(n)) % n
    if plane == 'x':
        slab = f[(-x) % n]
    elif plane == 'y':
        slab = f[x, rev, :]
    elif plane == 'z':
        slab = f[(-x) % n, rev, :].conj()
    else:
        raise ValueError('Unknown plane')
    return -slab if component == 'xyz'.index(plane) else slab


def reflect(f, plane, component):
    result = np.empty_like(f)
    for x in range(f.shape[0]):
        result[x] = reflected_slab(f, plane, x, component)
    return result


def project(fields, planes):
    # Fresh arrays avoid corrupting reflected partner modes during projection.
    for plane in planes:
        for c in range(3):
            fields[c] = np.float32(0.5) * (fields[c] + reflect(fields[c], plane, c))
    return fields



MIRRORS = {
    'x=y': ((1,0,2),(1,1,1)), 'x=-y': ((1,0,2),(-1,-1,1)),
    'x=z': ((2,1,0),(1,1,1)), 'x=-z': ((2,1,0),(-1,1,-1)),
    'y=z': ((0,2,1),(1,1,1)), 'y=-z': ((0,2,1),(1,-1,-1))}
CUBIC_PLANES = list('xyz') + list(MIRRORS)

def transformed_slab(fields, perm, signs, x, component):
    # Q[c,perm[c]]=signs[c]; source wavevector is Q.T @ k.
    n=fields[0].shape[0]
    k=np.arange(n); k[n//2:]-=n
    coords=np.broadcast_arrays(k[x], k[:,None], np.arange(n//2+1)[None,:])
    source=[None]*3
    for c in range(3): source[perm[c]]=signs[c]*coords[c]
    conjugate=source[2]<0
    source=[np.where(conjugate,-v,v) for v in source]
    values=fields[perm[component]][source[0]%n,source[1]%n,source[2]]
    return signs[component]*np.where(conjugate,values.conj(),values)

def mirror_slab(fields, plane, x, component):
    if plane in MIRRORS:
        return transformed_slab(fields,*MIRRORS[plane],x,component)
    return reflected_slab(fields[component],plane,x,component)

def repair_hermitian_boundaries(fields):
    n=fields[0].shape[0]; rev=(-np.arange(n))%n; report={}
    for name,f in zip('UVW',fields):
        error=norm=0.0; maximum=0.0
        for z in (0,n//2):
            a=f[:,:,z].astype(np.complex128)
            b=(.5*(a+a[np.ix_(rev,rev)].conj())).astype(f.dtype)
            d=b.astype(np.complex128)-a
            error+=float(np.sum(abs(d)**2)); norm+=float(np.sum(abs(a)**2))
            maximum=max(maximum,float(np.max(abs(d))))
            f[:,:,z]=b
        relative=float(np.sqrt(error/norm)) if norm else 0.0
        if relative>1e-5: raise RuntimeError('Excessive Hermitian boundary correction')
        report[name]=dict(relative_boundary_correction=relative,maximum_coefficient_change=maximum)
    return report

def project_cubic(fields):
    # Signed permutations: first average the 8 sign flips, then the 6 permutations.
    # This factorization is exactly the 48-element group average in exact arithmetic.
    project(fields,list('xyz'))
    output=[np.empty_like(f) for f in fields]
    for x in range(fields[0].shape[0]):
        for c in range(3):
            slab=np.zeros(fields[0].shape[1:],np.complex128)
            for perm in itertools.permutations(range(3)):
                slab+=transformed_slab(fields,perm,(1,1,1),x,c)
            output[c][x]=slab/6
    fields[:]=output
    return fields


def metrics(fields, planes):
    n = fields[0].shape[0]
    weights = np.ones(n//2+1); weights[1:-1] = 2
    norms = np.zeros(3)
    errors = {p: np.zeros(3) for p in planes}
    div2 = kenergy = 0.0
    k = np.arange(n, dtype=float); k[n//2:] -= n
    kz = np.arange(n//2+1, dtype=float)[None, :]
    ky = k[:, None]
    hermitian = nyquist = 0.0
    rev = (-np.arange(n)) % n
    for c, f in enumerate(fields):
        for z in (0, n//2):
            a = f[:, :, z].astype(np.complex128)
            den = np.linalg.norm(a)
            hermitian = max(hermitian, float(np.linalg.norm(a-a[np.ix_(rev,rev)].conj()) / max(den, 1e-300)))
        nyquist = max(nyquist, float(np.max(np.abs(f[n//2]))),
                     float(np.max(np.abs(f[:, n//2]))), float(np.max(np.abs(f[:, :, -1]))))
    for x in range(n):
        slabs = [f[x].astype(np.complex128) for f in fields]
        sq = [np.abs(a)**2 for a in slabs]
        for c in range(3):
            norms[c] += np.sum(weights * sq[c])
            for p in planes:
                d = slabs[c] - mirror_slab(fields, p, x, c)
                errors[p][c] += np.sum(weights * np.abs(d)**2)
        div = k[x]*slabs[0] + ky*slabs[1] + kz*slabs[2]
        div2 += np.sum(weights*np.abs(div)**2)
        kenergy += np.sum(weights*(k[x]**2+ky**2+kz**2)*sum(sq))
    residuals = {}
    for p, err in errors.items():
        components = [float(np.sqrt(e/(4*d))) if d > 0 else (0.0 if e == 0 else None)
                      for e, d in zip(err, norms)]
        residuals[p] = dict(total=float(np.sqrt(err.sum()/(4*norms.sum()))) if norms.sum()>0 else 0.0,
                            components=components)
    return dict(energy=float(0.5*norms.sum()/n**6),
                component_second_moments=(norms/n**6).tolist(),
                relative_divergence=float(np.sqrt(div2/kenergy)) if kenergy else 0.0,
                hermitian_residual=hermitian, nyquist_max_abs=nyquist,
                reflection_residuals=residuals)


def run(inputs, output_dir, planes=('x',), normalisation='none', tag='_reflect_x', symmetry='planes'):
    if symmetry not in ('planes','cubic'): raise ValueError('Unknown symmetry')
    planes = CUBIC_PLANES.copy() if symmetry=='cubic' else list(planes)
    if not planes or len(set(planes)) != len(planes) or any(p not in (CUBIC_PLANES if symmetry=='cubic' else list('xyz')) for p in planes):
        raise ValueError('Select distinct planes x, y, z')
    if normalisation not in ('none','common'):
        raise ValueError('normalisation must be none or common')
    if not tag or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in tag):
        raise ValueError('outputTag must contain only letters, digits, underscore or hyphen')
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f'Choose a new output directory: {out}')
    print('Reading spectral triplet', flush=True)
    fields = [read_field(p) for p in inputs]
    if len({f.shape for f in fields}) != 1:
        raise ValueError('Triplet dimensions differ')
    n = fields[0].shape[0]
    before = metrics(fields, planes)
    if before['hermitian_residual'] > 1e-5 or before['relative_divergence'] > 1e-5:
        raise ValueError(f'Input is not a valid solenoidal real field: {before}')
    if before['nyquist_max_abs'] != 0:
        raise ValueError('This utility requires zero Nyquist planes, as produced by the corrected crop')
    hermitian_correction=repair_hermitian_boundaries(fields)
    repaired_input=metrics(fields, planes)
    if repaired_input['relative_divergence']>1e-5 or repaired_input['hermitian_residual']>1e-5:
        raise RuntimeError(f'Repaired input validation failed: {repaired_input}')
    print('Projecting planes: '+','.join(planes), flush=True)
    if symmetry=='cubic': project_cubic(fields)
    else: project(fields, planes)
    projected = metrics(fields, planes)
    if projected['energy'] > before['energy']*(1+1e-6):
        raise RuntimeError('Projection increased energy')
    factor = 1.0
    if normalisation == 'common':
        if projected['energy'] <= max(before['energy']*1e-12, 1e-300):
            raise ValueError('Projected energy too small for common rescaling')
        factor = float(np.float32(np.sqrt(before['energy']/projected['energy'])))
        for f in fields:
            f *= np.float32(factor)
    after = metrics(fields, planes) if normalisation == 'common' else projected
    if after['hermitian_residual'] > 1e-5 or after['relative_divergence'] > 1e-5:
        raise RuntimeError(f'Output validation failed: {after}')
    if any(r['total'] > 1e-6 for r in after['reflection_residuals'].values()):
        raise RuntimeError('Output reflection check failed')
    if normalisation=='common' and abs(after['energy']/before['energy']-1)>1e-6:
        raise RuntimeError('Common energy restoration failed')
    metadata = dict(format_version=2, symmetry=symmetry, group_order=48 if symmetry=='cubic' else 2**len(planes),
        energy_definition='total including zero mode, R2C weighted / (2*N**6)', energy_target=before['energy'] if normalisation=='common' else None,
        hermitian_boundary_correction=hermitian_correction, input_after_hermitian_correction=repaired_input, resolution=n, planes=planes,
        plane_locations={p:0.0 for p in planes}, origin='first periodic grid point',
        assumption='Origin reflection selected pending professor confirmation',
        normalisation=normalisation, outputTag=tag, factor_a=factor,
        spectral_convention='unnormalized forward DFT; C array [kx,ky,kz real/imag]',
        inputs=[dict(path=str(Path(p).resolve()), bytes=Path(p).stat().st_size) for p in inputs],
        before=before, projected_before_rescale=projected, after=after)
    out.mkdir(parents=True, exist_ok=False)
    for c, f in zip('UVW', fields):
        name = out / f'ISO{n}{c}{tag}.h5'
        raw = np.empty((n,n,n+2), dtype=np.float32)
        raw[...,0::2] = f.real; raw[...,1::2] = f.imag
        with h5py.File(name, 'x') as h:
            h.create_dataset('u', data=raw, dtype='<f4')
            h.attrs['reflection_metadata'] = json.dumps(metadata, allow_nan=False)
        del raw
    (out/'reflection_metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print(json.dumps(metadata, indent=2), flush=True)
    print('SUCCESS: '+str(out), flush=True)
    return metadata


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', nargs=3, required=True, metavar=('U','V','W'))
    p.add_argument('--output-dir', required=True)
    p.add_argument('--symmetry', choices=['planes','cubic'], default='planes')
    p.add_argument('--planes', nargs='+', default=['x'], choices=['x','y','z'])
    p.add_argument('--normalisation', choices=['none','common'], default='none')
    p.add_argument('--output-tag', default=None)
    a = p.parse_args()
    tag=a.output_tag or ('_cubic_'+a.normalisation if a.symmetry=='cubic' else '_reflect_'+''.join(a.planes))
    run(a.inputs, a.output_dir, a.planes, a.normalisation, tag, a.symmetry)
