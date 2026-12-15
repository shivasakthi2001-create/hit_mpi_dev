#!/usr/bin/env python3
"""Analyze one or more fresh reduced ICs without saving full U/V/W fields."""
import argparse
import json
from pathlib import Path
import sys
from mpi_prepare_ic import communicator
from reduced_spectral_diagnostics import collect,plot
from mpi_reduced_pdf import run as pdf_run


def run(a,comm,MPI):
    out=Path(a.output).resolve()
    if comm.rank==0:
        if out.exists():raise FileExistsError('Use a new analysis directory')
        out.mkdir(parents=True)
    comm.Barrier();reports=[]
    for index,path in enumerate(a.inputs,1):
        case=out/('case_%02d'%index)
        if comm.rank==0:print('Spectral diagnostics: '+str(path),flush=True)
        data=collect(path,comm,MPI,a.tile)
        if comm.rank==0:
            case.mkdir();report=plot(data,case/'spectra');reports.append(report)
        comm.Barrier()
        if not a.spectra_only:
            args=argparse.Namespace(input=path,output=str(case/'pdf'),bins=a.bins,workers=a.workers,max_gib_per_rank=a.max_gib_per_rank)
            pdf_run(args,comm,MPI)
            if comm.rank==0:
                pdf=json.loads((case/'pdf'/'analysis_complete.json').read_text())
                import numpy as np
                if not np.allclose([p['variance'] for p in pdf['statistics']],data['report']['component_variances'],rtol=3e-6,atol=1e-12):raise ValueError('Physical/spectral variance check failed')
        comm.Barrier()
    if comm.rank==0:
        # Overlay the radial spectra of the supplied reduced snapshots.
        import matplotlib
        matplotlib.use('Agg',force=True)
        import matplotlib.pyplot as plt
        import numpy as np
        fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
        for i,r in enumerate(reports,1):
            table=np.loadtxt(out/('case_%02d'%i)/'spectra'/'radial.csv',delimiter=',',skiprows=1)
            mask=(table[:,0]>0)&(table[:,1]>0)
            ax.loglog(table[mask,0],table[mask,1],label='Case %d: %s'%(i,Path(r['input']).name))
        ax.set(xlabel='k',ylabel='E(k)');ax.grid(True,alpha=.25);ax.legend(loc='upper left',bbox_to_anchor=(1.01,1));fig.suptitle('Reduced initial-condition spectra')
        fig.savefig(out/'spectrum_comparison.png',dpi=160,bbox_inches='tight');plt.close(fig)
        (out/'analysis_complete.json').write_text(json.dumps(dict(status='complete',ranks=comm.size,spectra_only=a.spectra_only,cases=reports,PDFs='full-domain snapshot' if not a.spectra_only else 'not requested'),indent=2,allow_nan=False))
    comm.Barrier()


def parser():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('inputs',nargs='+');p.add_argument('--output',required=True)
    p.add_argument('--tile',type=int,default=32);p.add_argument('--spectra-only',action='store_true')
    p.add_argument('--bins',type=int,default=100);p.add_argument('--workers',type=int,default=1);p.add_argument('--max-gib-per-rank',type=float,default=8);p.add_argument('--serial',action='store_true')
    return p


if __name__=='__main__':
    a=parser().parse_intermixed_args();comm,MPI=communicator(a.serial)
    try:run(a,comm,MPI)
    except Exception as exc:
        print('ERROR rank %d: %s'%(comm.rank,exc),file=sys.stderr,flush=True)
        if MPI and comm.size>1:comm.Abort(1)
        raise
