#!/usr/bin/env python3
"""Bounded-memory spectral triplet resize. No FFT; input and output are packed R2C."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import h5py
import numpy as np


def modes(n):
    k=np.arange(n); k[n//2:]-=n
    return k


def validate_inputs(ns, nt, inputs):
    if min(ns,nt)<8 or ns%2 or nt%2: raise ValueError('Require even NS, NT >= 8')
    paths=[Path(p).resolve() for p in inputs]
    if len(paths)!=3 or len(set(paths))!=3: raise ValueError('Need distinct U/V/W inputs')
    for path in paths:
        with h5py.File(path,'r') as h:
            if 'u' not in h or h['u'].shape!=(ns,ns,ns+2) or h['u'].dtype.kind!='f':
                raise ValueError('Invalid spectral triplet shape/type: '+str(path))
            for x in range(ns):
                a=h['u'][x]
                if not np.isfinite(a).all(): raise ValueError('Nonfinite source: '+str(path))
                # Upsampling a nonzero unpaired Nyquist mode needs an explicit
                # splitting convention. Never silently lose it or invent phases.
                if nt>=ns and (np.any(a[ns//2]) or np.any(a[:,-2:]) or (x==ns//2 and np.any(a))):
                    raise ValueError('Upsampling/identity requires zero source Nyquist planes: '+str(path))
    return paths


def expected_slab(dataset, ns, nt, x):
    out=np.zeros((nt,nt+2),np.float32)
    k=modes(nt); limit=min(ns,nt)//2
    if abs(k[x])>=limit: return out
    valid=np.flatnonzero(abs(k)<limit); source_y=k[valid]%ns
    source=dataset[int(k[x]%ns)]
    scale=np.float32((nt/ns)**3)
    out[valid,:2*limit]=source[source_y,:2*limit]*scale
    return out


def target_metrics(paths,n):
    weights=np.ones(n//2+1); weights[1:-1]=2
    k=modes(n); z=np.arange(n//2+1); rev=(-np.arange(n))%n
    energy=div=den=herm=hp=0.
    nyquist=0.
    with ExitStack() as stack:
        ds=[stack.enter_context(h5py.File(p,'r'))['u'] for p in paths]
        for x in range(n):
            fields=[]
            for d in ds:
                raw=d[x]; a=raw[:,::2].astype(np.complex128)+1j*raw[:,1::2]
                if not np.isfinite(a).all(): raise ValueError('Nonfinite target')
                fields.append(a)
                energy+=float(np.sum(weights*abs(a)**2))
                nyquist=max(nyquist,float(np.max(abs(a[n//2]))),float(np.max(abs(a[:,-1]))))
                if x==n//2: nyquist=max(nyquist,float(np.max(abs(a))))
                raw_partner=d[(-x)%n]
                partner=raw_partner[:,::2].astype(np.complex128)+1j*raw_partner[:,1::2]
                for iz in (0,n//2):
                    herm+=float(np.sum(abs(a[:,iz]-partner[rev,iz].conj())**2))
                    hp+=float(np.sum(abs(a[:,iz])**2))
            dot=k[x]*fields[0]+k[:,None]*fields[1]+z*fields[2]
            div+=float(np.sum(weights*abs(dot)**2))
            den+=float(np.sum(weights*(k[x]**2+k[:,None]**2+z**2)*sum(abs(a)**2 for a in fields)))
    return dict(energy=energy/(2*n**6),relative_divergence=float(np.sqrt(div/max(den,1e-300))),
                hermitian_relative_l2=float(np.sqrt(herm/max(hp,1e-300))),nyquist_max_abs=nyquist)


def resize(ns,nt,inputs,outputs,report=None):
    inputs=validate_inputs(ns,nt,inputs)
    outputs=[Path(p).resolve() for p in outputs]
    if len(outputs)!=3 or len(set(outputs))!=3 or any(p in inputs or p.exists() for p in outputs):
        raise ValueError('Need three distinct, new output paths')
    if report and Path(report).exists(): raise FileExistsError(report)
    for source,target in zip(inputs,outputs):
        with h5py.File(source,'r') as src, h5py.File(target,'x') as dst:
            d=dst.create_dataset('u',shape=(nt,nt,nt+2),dtype='<f4')
            for x in range(nt): d[x]=expected_slab(src['u'],ns,nt,x)
    return validate_outputs(ns,nt,inputs,outputs,report,check_inputs=False)


def validate_outputs(ns,nt,inputs,outputs,report=None,check_inputs=True):
    """Read-only validation of CPU or CUDA outputs; never rewrites coefficients."""
    inputs=validate_inputs(ns,nt,inputs) if check_inputs else inputs
    outputs=[Path(p).resolve() for p in outputs]
    if len(outputs)!=3 or len(set(outputs))!=3 or any(p in inputs for p in outputs):
        raise ValueError('Need three distinct output files, separate from inputs')
    if report and Path(report).exists(): raise FileExistsError(report)
    for path in outputs:
        with h5py.File(path,'r') as h:
            if 'u' not in h or h['u'].shape!=(nt,nt,nt+2) or h['u'].dtype.kind!='f':
                raise ValueError('Invalid target shape/type: '+str(path))
    # Reopen outputs; compare retained modes and all zero padding, independently
    # of later solver filtering/projection. Report uses Fourier-series scaling.
    err=norm=0.
    for source,target in zip(inputs,outputs):
        with h5py.File(source,'r') as src,h5py.File(target,'r') as dst:
            for x in range(nt):
                expected=expected_slab(src['u'],ns,nt,x).astype(np.float64)
                actual=dst['u'][x].astype(np.float64)
                err+=float(np.sum((actual-expected)**2)); norm+=float(np.sum(expected**2))
    m=target_metrics(outputs,nt)
    relative=float(np.sqrt(err/max(norm,1e-300)))
    if relative>1e-6 or m['relative_divergence']>1e-5 or m['hermitian_relative_l2']>1e-5 or m['nyquist_max_abs']!=0:
        raise ValueError('Resize validation failed: '+str(m))
    result=dict(source_grid=ns,target_grid=nt,operation='downsample' if nt<ns else 'upsample' if nt>ns else 'identity',
                coefficient_scale=(nt/ns)**3,relative_mapping_error=relative,target_metrics=m,
                inputs=list(map(str,inputs)),outputs=list(map(str,outputs)),status='validated')
    if report:
        with open(report,'x') as f: json.dump(result,f,indent=2,allow_nan=False)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('ns',type=int);p.add_argument('nt',type=int)
    p.add_argument('inputs',nargs=3);p.add_argument('outputs',nargs=3);p.add_argument('--report')
    p.add_argument('--validate-only',action='store_true',help='Validate existing CUDA/CPU outputs without rewriting')
    a=p.parse_args(); operation=validate_outputs if a.validate_only else resize
    print(json.dumps(operation(a.ns,a.nt,a.inputs,a.outputs,a.report),indent=2))
