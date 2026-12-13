#!/usr/bin/env python3
"""Full-grid PDFs from one reduced file. MPI slab inverse FFT; no velocity files.

One component at a time. This stage DOES need distributed dense arrays and FFT
transpose communication; the preprocessor does not. Memory/count preflight is
mandatory. Current FFT requires N divisible by ranks and 32-bit MPI counts.
"""
import argparse
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from scipy.fft import ifft,irfft2
from mpi_prepare_ic import communicator
from spectral_tiles import ReducedSource,signed_indices


def physical_component(path,c,comm,MPI,workers):
    with h5py.File(path,'r') as h:
        n=h['v'].shape[0]; m=n//comm.size; z=n//2+1
        f=np.empty((m,n,z),np.complex64)
        for local in range(m):
            x=comm.rank*m+local
            if c==0:
                reader=ReducedSource(h)
                f[local]=reader.raw([signed_indices(x,x+1,n),signed_indices(0,n,n),np.arange(z)])[0,0]
            else:
                raw=h['vw'[c-1]][x];f[local]=raw[...,::2]+1j*raw[...,1::2]
    # Inverse along ky while each kx slab owns the entire ky direction.
    f=ifft(f,axis=1,workers=workers,overwrite_x=True)
    if comm.size>1:
        send=np.ascontiguousarray(f.transpose(1,0,2)).reshape(comm.size,m,m,z)
        del f
        recv=np.empty_like(send)
        comm.Alltoall([send,MPI.COMPLEX],[recv,MPI.COMPLEX])
        del send
        f=np.ascontiguousarray(recv.transpose(0,2,1,3)).reshape(n,m,z)
        del recv
    # Each rank now owns full kx,kz planes for its local physical y values.
    result=irfft2(f,s=(n,n),axes=(0,2),workers=workers,overwrite_x=True)
    del f
    if not np.isfinite(result).all():raise ValueError('Nonfinite inverse FFT result')
    return result


def run(a,comm,MPI):
    with h5py.File(a.input,'r') as h:
        ReducedSource(h);n=h['v'].shape[0]
        if n%2 or n<8 or n%comm.size:raise ValueError('Even N>=8 must be divisible by MPI ranks')
        if float(h['time'][0])!=0:raise ValueError('Expected fresh initial conditions')
    if a.bins<2 or a.workers<1 or not np.isfinite(a.max_gib_per_rank) or a.max_gib_per_rank<=0:raise ValueError('Invalid options')
    m=n//comm.size; z=n//2+1
    # Conservative planning estimate, not a hard allocator/RSS bound.
    estimated=8*8*m*n*z+2*4*m*n*n
    if estimated>a.max_gib_per_rank*2**30:raise MemoryError('FFT planning estimate %.2f GiB/rank exceeds budget; use more ranks or a smaller field'%(estimated/2**30))
    if m*n*z>np.iinfo(np.int32).max:raise ValueError('FFT MPI buffer exceeds supported 32-bit count range; use more ranks')
    out=Path(a.output).resolve()
    if comm.rank==0:
        if out.exists():raise FileExistsError('Use a new PDF output directory')
        out.mkdir(parents=True)
    comm.Barrier(); summaries=[]
    for c,name in enumerate('uvw'):
        if comm.rank==0:print('Full-grid inverse FFT and PDF: '+name,flush=True)
        field=physical_component(a.input,c,comm,MPI,a.workers)
        # Chunk arithmetic avoids a second full double-precision volume.
        local_sum=local_sq=0.
        for slab in field:
            d=slab.astype(np.float64);local_sum+=d.sum();local_sq+=np.sum(d*d)
        sums=comm.allreduce(np.array([local_sum,local_sq]),op=MPI.SUM if MPI else None)
        mean=sums[0]/n**3;variance=max(sums[1]/n**3-mean*mean,0.);sigma=np.sqrt(variance)
        lo=comm.allreduce(float(field.min())-mean,op=MPI.MIN if MPI else None)
        hi=comm.allreduce(float(field.max())-mean,op=MPI.MAX if MPI else None)
        if lo==hi:lo-=.5;hi+=.5
        edges=np.linspace(lo,hi,a.bins+1);counts=np.zeros(a.bins,np.int64);third=fourth=0.
        for slab in field:
            d=slab.astype(np.float64)-mean
            counts+=np.histogram(d,edges)[0];third+=np.sum(d**3);fourth+=np.sum(d**4)
        del field
        counts=comm.allreduce(counts,op=MPI.SUM if MPI else None)
        moments=comm.allreduce(np.array([third,fourth]),op=MPI.SUM if MPI else None)
        if int(counts.sum())!=n**3:raise ValueError('Histogram sample loss')
        density=counts/(n**3*np.diff(edges));centers=(edges[:-1]+edges[1:])/2
        if comm.rank==0:
            np.savetxt(out/('PDF_'+name+'.csv'),np.column_stack((edges[:-1],edges[1:],centers,counts,density)),delimiter=',',header='left,right,fluctuation,count,density',comments='',fmt=['%.17g','%.17g','%.17g','%d','%.17g'])
            import matplotlib
            matplotlib.use('Agg',force=True)
            import matplotlib.pyplot as plt
            fig,ax=plt.subplots();ax.plot(centers,density);ax.set(xlabel=name+' - spatial mean',ylabel='Probability density',title='Full-domain initial velocity PDF: '+name)
            fig.savefig(out/('PDF_'+name+'.png'),dpi=160,bbox_inches='tight');plt.close(fig)
            if sigma>0:
                np.savetxt(out/('PDF_'+name+'_standardized.csv'),np.column_stack((centers/sigma,sigma*density)),delimiter=',',header='fluctuation_over_sigma,sigma_times_density',comments='')
            summaries.append(dict(component=name,mean=float(mean),variance=float(variance),sigma=float(sigma),samples=int(counts.sum()),area=float(np.sum(density*np.diff(edges))),skewness=float(moments[0]/n**3/sigma**3) if sigma else None,flatness=float(moments[1]/n**3/sigma**4) if sigma else None))
    if comm.rank==0:
        (out/'analysis_complete.json').write_text(json.dumps(dict(status='complete',input=str(Path(a.input).resolve()),resolution=n,ranks=comm.size,workers=a.workers,bins=a.bins,estimated_fft_gib_per_rank=estimated/2**30,statistics=summaries,method='full grid; distributed inverse ky then xz; no filtered preview; no saved velocity arrays'),indent=2))
    comm.Barrier()


def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input');p.add_argument('--output',required=True)
    p.add_argument('--bins',type=int,default=100);p.add_argument('--workers',type=int,default=1);p.add_argument('--max-gib-per-rank',type=float,default=8.);p.add_argument('--serial',action='store_true');return p


if __name__=='__main__':
    a=parser().parse_args();comm,MPI=communicator(a.serial)
    try:run(a,comm,MPI)
    except Exception as exc:
        print('ERROR rank %d: %s'%(comm.rank,exc),file=sys.stderr,flush=True)
        if MPI and comm.size>1:comm.Abort(1)
        raise
