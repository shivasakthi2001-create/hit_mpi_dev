#!/usr/bin/env python3
"""CPU fresh-IC initialization matching dev's documented zero-step operations.
No solver execution, forcing, FFT, restart restoration or coordinate symmetry.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import time
import h5py
import numpy as np
from reduced_ic import unpack, write_dataset, validate, check, dump_json
from reflect_ic import repair_hermitian_boundaries, metrics


def project_fields(fields, workers=1):
    """Disjoint x slabs share arrays; NumPy arithmetic runs in CPU threads."""
    n=fields[0].shape[0]
    if n<8 or n%2 or any(f.shape!=(n,n,n//2+1) or f.dtype!=np.complex64 for f in fields):
        raise ValueError('Require matching complex64 even cubic R2C fields, N >= 8')
    if not isinstance(workers,int) or workers<1: raise ValueError('Positive integer workers required')
    if any(not np.isfinite(f).all() for f in fields): raise ValueError('Nonfinite input')
    k=np.arange(n,dtype=np.float32); k[n//2:]-=n
    ky=k[:,None]; kz=np.arange(n//2+1,dtype=np.float32)[None,:]
    cutoff=np.sqrt(np.float32(2))/np.float32(3)*np.float32(n)
    def slab(x):
        kk=k[x]*k[x]+ky*ky+kz*kz
        keep=np.floor(np.sqrt(kk)+np.float32(.5))<=cutoff
        a=[f[x] for f in fields]
        for f in a: f[~keep]=0
        dot=a[0]*k[x]+a[1]*ky+a[2]*kz
        safe=np.where(kk<np.float32(.5),np.float32(1),kk)
        for f,kc in zip(a,(k[x],ky,kz)): f-=dot*kc/safe
        if x==0:
            for f in a: f[0,0]=0
    if workers==1:
        for x in range(n): slab(x)
    else:
        with ThreadPoolExecutor(max_workers=min(workers,n)) as pool:
            list(pool.map(slab,range(n)))
    return fields


def initialize(inputs, output, nu, workers=1):
    start=time.perf_counter()
    if not math.isfinite(nu) or nu<=0: raise ValueError('Viscosity must be finite and positive')
    if not isinstance(workers,int) or workers<1: raise ValueError('Positive integer workers required')
    inputs=[Path(p).resolve() for p in inputs]
    if len(inputs)!=3 or len(set(inputs))!=3: raise ValueError('Need distinct U/V/W input files')
    out=Path(output).resolve()
    names=('initialized_full.h5','initial.projected-reduced.h5','validation.json','cpu_projection.json')
    if any((out/name).exists() for name in names): raise FileExistsError('Projection outputs already exist')
    fields=[]
    for path in inputs:
        with h5py.File(path,'r') as h: fields.append(unpack(h['u']))
    n=fields[0].shape[0]
    if n<8 or n%2 or any(f.shape!=(n,n,n//2+1) for f in fields): raise ValueError('Invalid triplet shape')
    before=metrics(fields,[])
    if before['nyquist_max_abs']!=0 or before['hermitian_residual']>1e-5:
        raise ValueError('Require zero Nyquist planes and Hermitian source from validated resizing')
    project_fields(fields,workers)
    correction=repair_hermitian_boundaries(fields)
    after=check(fields)
    if after['energy']>before['energy']*(1+1e-6): raise ValueError('Projection increased energy')
    metadata=dict(resolution=n,inputs=list(map(str,inputs)),nu=nu,cpu_workers=workers,
        operations=['rounded-shell dealias','zero mean','solenoidal projection','Hermitian boundary repair'],
        before=before,after=after,hermitian_correction=correction,
        purpose='fresh IC; use read.file, not restart.from',
        equivalence='CPU formulas; CUDA FMA/rounding and GPU reload regression not yet validated')
    out.mkdir(parents=True,exist_ok=True)
    # Exclusive files; the final JSON is the completion marker, not file existence.
    for filename,reduced in ((names[0],False),(names[1],True)):
        with h5py.File(out/filename,'x') as h:
            for c,f in zip('uvw',fields):
                write_dataset(h,'u_kx0' if reduced and c=='u' else c, f[0] if reduced and c=='u' else f)
            h['nu']=np.array([nu],np.float64)
            h['time']=np.array([0.],np.float64)
            h['n_file']=np.array([0],np.uint32)
            h.attrs['initial_condition_metadata']=json.dumps(metadata,allow_nan=False)
    del fields
    validation=validate(out/names[0],out/names[1],out/names[2])
    metadata['reconstruction_error']=validation['reconstruction_error']
    metadata['elapsed_seconds']=time.perf_counter()-start
    metadata['status']='CPU projection and on-disk reconstruction validated; GPU regression pending'
    dump_json(out/names[3],metadata)
    return metadata


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('inputs',nargs=3)
    p.add_argument('--output-dir',required=True)
    p.add_argument('--nu',type=float,required=True,help='Physical solver viscosity; never inferred from grid alone')
    p.add_argument('--workers',type=int,default=1)
    a=p.parse_args()
    print(json.dumps(initialize(a.inputs,a.output_dir,a.nu,a.workers),indent=2,allow_nan=False))
