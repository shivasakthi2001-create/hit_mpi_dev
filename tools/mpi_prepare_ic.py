#!/usr/bin/env python3
"""MPI tiled IC preparation; one reduced output, no full component intermediates.

Ranks independently read source hyperslabs. Symmetry partners are evaluated from
read-only source blocks (I/O instead of volume exchanges). Rank zero writes one
bounded tile at a time to serial incremental/chunked HDF5: portable sparse output
without requiring MPI-enabled h5py. Does not change production run.conf.
"""
import argparse
import itertools
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
import h5py
import numpy as np
from spectral_tiles import Source,active_tiles,axes_for,norms,pack,reconstruct_block,ReducedSource


class Serial:
    rank=0; size=1
    def allreduce(self,x,op=None): return x
    def bcast(self,x,root=0): return x
    def Barrier(self): pass


def communicator(serial):
    if serial:
        if any(int(os.environ.get(k,'1'))>1 for k in ('OMPI_COMM_WORLD_SIZE','PMI_SIZE','PMIX_SIZE')):
            raise ValueError('--serial must not be launched with multiple MPI ranks')
        return Serial(),None
    from mpi4py import MPI
    return MPI.COMM_WORLD,MPI


def nyquist_scan(source,comm,tile):
    """Full input finite check; O(tile^3) memory, even when upscaling sparse output."""
    ns=source.ns; maximum=0.
    jobs=itertools.product(range(3),range(0,ns,tile),range(0,ns,tile),range(0,ns//2+1,tile))
    for index,(c,x,y,z) in enumerate(jobs):
        if index%comm.size!=comm.rank: continue
        X=min(x+tile,ns);Y=min(y+tile,ns);Z=min(z+tile,ns//2+1)
        a=source.ds[c][x:X,y:Y,2*z:2*Z]
        if not np.isfinite(a).all(): raise ValueError('Nonfinite source data')
        if x<=ns//2<X: maximum=max(maximum,float(np.max(abs(a[ns//2-x]))))
        if y<=ns//2<Y: maximum=max(maximum,float(np.max(abs(a[:,ns//2-y]))))
        if z<=ns//2<Z: maximum=max(maximum,float(np.max(abs(a[...,2*(ns//2-z):2*(ns//2-z)+2]))))
    return maximum


def reduced_read(h,box,axes):
    x,X,y,Y,z,Z=box
    f=np.zeros((3,X-x,Y-y,Z-z),np.complex64)
    for c,key in ((1,'v'),(2,'w')):
        a=h[key][x:X,y:Y,2*z:2*Z]; f[c]=a[...,::2]+1j*a[...,1::2]
    if x==0:
        a=h['u_kx0'][y:Y,2*z:2*Z];f[0,0]=a[...,::2]+1j*a[...,1::2]
    return reconstruct_block(f,axes)


def write_tile(h,box,f):
    x,X,y,Y,z,Z=box
    for c,key in ((1,'v'),(2,'w')):
        if np.any(f[c]): h[key][x:X,y:Y,2*z:2*Z]=pack(f[c])
    if x==0 and np.any(f[0,0]): h['u_kx0'][y:Y,2*z:2*Z]=pack(f[0,0])


def prepare(a,comm,MPI):
    start=time.perf_counter(); ns=a.source_n; nt=a.target_n
    if min(ns,nt)<8 or ns%2 or nt%2: raise ValueError('Even grids >=8 required')
    if not 1<=a.tile<=128: raise ValueError('tile must be between 1 and 128')
    if a.normalisation=='common' and a.symmetry=='none': raise ValueError('Common scaling requires symmetry')
    if not math.isfinite(a.energy_in) or a.energy_in<=0: raise ValueError('Invalid energy_in')
    if not math.isfinite(a.reference_res) or a.reference_res<=0 or a.reference_nss<8 or a.reference_nss%2: raise ValueError('Invalid reference')
    res=a.reference_res*nt/a.reference_nss
    re=(math.sqrt(2)/3*nt/res)**(4/3)*float(np.float32(a.energy_in))**(-1/3)
    nu=1/re
    if not math.isfinite(nu) or nu<=0: raise ValueError('Invalid viscosity')
    paths=[str(Path(p).resolve()) for p in a.inputs]
    if len(set(paths))!=3: raise ValueError('Three distinct input files required')
    out=Path(a.output).resolve(); tmp=out.with_name(out.name+'.partial')
    report=out.with_suffix('.json')
    if comm.rank==0:
        if any(p.exists() for p in (out,tmp,report,out.with_suffix('.spectrum.csv'))): raise FileExistsError('Use a new output name')
        out.parent.mkdir(parents=True,exist_ok=True)
    comm.Barrier()
    source=Source(paths,ns,nt)
    try:
        if comm.rank==0: print('Scanning input, then validating/projecting active support',flush=True)
        nyq=nyquist_scan(source,comm,a.tile)
        nyq=comm.allreduce(nyq,op=MPI.MAX if MPI else None)
        if nt>=ns and nyq!=0: raise ValueError('Upscaling/identity requires zero source Nyquist planes')
        totals=np.zeros(8)
        for i,box in enumerate(active_tiles(ns,nt,a.tile)):
            if i%comm.size!=comm.rank: continue
            axes=axes_for(box,nt); raw=source.raw(axes); base=source.base(axes)
            selected=base if a.symmetry=='none' else source.evaluate(axes,a.symmetry)
            totals[:3]+=norms(raw,axes,nt);totals[3]+=norms(base,axes,nt)[0];totals[4]+=norms(selected,axes,nt)[0]
            # Quantify input Hermitian boundary discrepancy before repairing.
            if axes[2][0]==0:
                p=source.raw([-axes[0],-axes[1],np.array([0])])
                totals[5]+=float(np.sum(abs(raw[:,:,:,0].astype(complex)-p[:,:,:,0].conj())**2))
                totals[6]+=float(np.sum(abs(raw[:,:,:,0].astype(complex))**2))
        totals=comm.allreduce(totals,op=MPI.SUM if MPI else None)
        if math.sqrt(totals[1]/max(totals[2],1e-300))>1e-5: raise ValueError('Source retained divergence exceeds tolerance')
        if math.sqrt(totals[5]/max(totals[6],1e-300))>1e-5: raise ValueError('Source Hermitian error exceeds tolerance')
        if totals[4]>totals[3]*(1+1e-6): raise ValueError('Symmetry increased energy')
        factor=1.
        if a.normalisation=='common':
            if totals[4]<=max(1e-300,totals[3]*1e-12): raise ValueError('Too little symmetric energy for common scaling')
            factor=float(np.float32(math.sqrt(totals[3]/totals[4])))
        if comm.rank==0:
            print('Writing reduced output; no full U/V/W intermediates',flush=True)
            h=h5py.File(tmp,'x')
            for key in ('v','w'):
                h.create_dataset(key,(nt,nt,nt+2),dtype='<f4',chunks=(min(a.tile,nt),min(a.tile,nt),min(2*a.tile,nt+2)),fillvalue=0)
            h.create_dataset('u_kx0',(nt,nt+2),dtype='<f4',chunks=(min(a.tile,nt),min(2*a.tile,nt+2)),fillvalue=0)
            h['nu']=np.array([nu],np.float64);h['time']=np.array([0.],np.float64);h['n_file']=np.array([0],np.uint32)
        # One bounded message per peer per round; no whole-volume gather.
        iterator=iter(active_tiles(ns,nt,a.tile))
        while True:
            batch=list(itertools.islice(iterator,comm.size))
            if not batch: break
            if comm.rank<len(batch):
                box=batch[comm.rank]; fields=source.evaluate(axes_for(box,nt),a.symmetry)*np.float32(factor)
                if comm.rank: comm.send(fields,dest=0,tag=17)
            if comm.rank==0:
                for rank,box in enumerate(batch):
                    f=fields if rank==0 else comm.recv(source=rank,tag=17)
                    write_tile(h,box,f)
        if comm.rank==0: h.close()
        comm.Barrier()
        if comm.rank==0: print('Validating saved reduced field',flush=True)
        total=np.zeros(7); max_error=0.
        shells=np.zeros(int(math.ceil(math.sqrt(3)*nt/2))+1);component_norms=np.zeros(3)
        generators=[]
        if a.symmetry!='none':
            for c in (range(3) if a.symmetry=='cubic' else ['xyz'.index(c) for c in a.symmetry]):
                signs=[1,1,1];signs[c]=-1;generators.append(((0,1,2),tuple(signs)))
            if a.symmetry=='cubic':generators.extend([((1,0,2),(1,1,1)),((0,2,1),(1,1,1))])
        symmetry_errors=np.zeros(len(generators))
        with h5py.File(tmp,'r') as saved:
            reader=ReducedSource(saved)
            for i,box in enumerate(active_tiles(ns,nt,a.tile)):
                if i%comm.size!=comm.rank: continue
                axes=axes_for(box,nt);actual=reduced_read(saved,box,axes)
                expected=source.evaluate(axes,a.symmetry)*np.float32(factor)
                total[:3]+=norms(actual,axes,nt)
                from spectral_tiles import mesh
                k=mesh(axes);weight=np.where((k[2]==0)|(abs(k[2])==nt//2),1.,2.)
                power=abs(actual.astype(np.complex128))**2*weight
                component_norms+=power.sum(axis=(1,2,3))
                shell=np.floor(np.sqrt(sum(q*q for q in k))+.5).astype(np.int64)
                shells+=np.bincount(shell.ravel(),weights=power.sum(axis=0).ravel(),minlength=len(shells))
                total[3]+=norms(actual-expected,axes,nt)[0]; total[4]+=norms(expected,axes,nt)[0]
                max_error=max(max_error,float(np.max(abs(actual-expected))))
                if axes[2][0]==0:
                    partner=reader.raw([-axes[0],-axes[1],np.array([0])])
                    total[5]+=float(np.sum(abs(actual[:,:,:,0].astype(complex)-partner[:,:,:,0].conj())**2))
                    total[6]+=float(np.sum(abs(actual[:,:,:,0].astype(complex))**2))
                for g,(perm,signs) in enumerate(generators):
                    symmetry_errors[g]+=norms(actual-reader.transformed(axes,perm,signs),axes,nt)[0]
        total=comm.allreduce(total,op=MPI.SUM if MPI else None)
        shells=comm.allreduce(shells,op=MPI.SUM if MPI else None)/(2*nt**6)
        component_norms=comm.allreduce(component_norms,op=MPI.SUM if MPI else None)/nt**6
        max_error=comm.allreduce(max_error,op=MPI.MAX if MPI else None)
        error=math.sqrt(total[3]/max(total[4],1e-300));div=math.sqrt(total[1]/max(total[2],1e-300))
        symmetry_errors=comm.allreduce(symmetry_errors,op=MPI.SUM if MPI else None)
        residuals=np.sqrt(symmetry_errors/max(4*total[0],1e-300))
        herm=math.sqrt(total[5]/max(total[6],1e-300))
        if np.any(residuals>1e-6) or herm>1e-5: raise ValueError('Saved Hermitian/symmetry validation failed')
        if error>1e-6 or div>1e-5: raise ValueError('Saved reduced validation failed')
        if a.normalisation=='common' and abs(total[0]/totals[3]-1)>1e-6: raise ValueError('Energy restoration failed')
        if comm.rank==0:
            with h5py.File(tmp,'r') as saved:
                storage=sum(saved[k].id.get_storage_size() for k in ('v','w','u_kx0'))
            metadata=dict(status='validated',source_grid=ns,target_grid=nt,inputs=paths,symmetry=a.symmetry,normalisation=a.normalisation,factor_a=factor,
                RES=res,nu=nu,energy_in=a.energy_in,component_second_moments=component_norms.tolist(),reference_nss=a.reference_nss,reference_res=a.reference_res,
                coefficient_scale=float(source.scale),energy_before_symmetry=float(totals[3]/(2*nt**6)),energy=float(total[0]/(2*nt**6)),
                relative_divergence=div,hermitian_relative_l2=herm,symmetry_generator_residuals=residuals.tolist(),reconstruction_relative_l2=error,max_coefficient_error=max_error,
                stored_dataset_bytes=storage,logical_dataset_bytes=4*(2*nt*nt*(nt+2)+nt*(nt+2)),
                ranks=comm.size,tile=a.tile,writer='rank-zero serial incremental chunked HDF5',
                input_nyquist_max=nyq,input_hermitian_relative_l2=float(math.sqrt(totals[5]/max(totals[6],1e-300))),
                elapsed_seconds=time.perf_counter()-start,python=platform.python_version(),numpy=np.__version__,hdf5=h5py.version.hdf5_version,
                mpi=MPI.Get_library_version() if MPI else 'serial',
                note='Fresh IC via read.file; production run.conf unchanged. GPU reload/50-step regression pending.')
            with h5py.File(tmp,'r+') as saved: saved.attrs['initial_condition_metadata']=json.dumps(metadata,allow_nan=False)
            # Exclusive publication on the same filesystem; retain .partial on failure.
            os.link(tmp,out);tmp.unlink()
            np.savetxt(out.with_suffix('.spectrum.csv'),np.column_stack((np.arange(len(shells)),shells)),delimiter=',',header='k,energy_shell',comments='')
            with report.open('x') as f: json.dump(metadata,f,indent=2,allow_nan=False)
            print('SUCCESS: '+str(out),flush=True)
        comm.Barrier()
    finally: source.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source_n',type=int);p.add_argument('target_n',type=int);p.add_argument('inputs',nargs=3)
    p.add_argument('--output',required=True);p.add_argument('--tile',type=int,default=16)
    p.add_argument('--reference-nss',type=int,required=True);p.add_argument('--reference-res',type=float,required=True)
    p.add_argument('--energy-in',type=float,default=1.)
    p.add_argument('--symmetry',choices=['none','x','y','z','xy','xz','yz','xyz','cubic'],default='none')
    p.add_argument('--normalisation',choices=['none','common'],default='none');p.add_argument('--serial',action='store_true')
    return p


if __name__=='__main__':
    args=parser().parse_args(); comm,MPI=communicator(args.serial)
    try: prepare(args,comm,MPI)
    except Exception as exc:
        print('ERROR rank %d: %s'%(comm.rank,exc),file=sys.stderr,flush=True)
        if MPI and comm.size>1: comm.Abort(1)
        raise
