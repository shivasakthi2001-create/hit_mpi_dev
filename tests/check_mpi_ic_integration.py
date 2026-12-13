"""Run explicitly: python tests/check_mpi_ic_integration.py --mpiexec PATH.
Uses temporary N32 fixtures; never touches production initial conditions.
"""
import argparse,json,subprocess,sys,tempfile
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from cpu_project_ic import project_fields
from reduced_ic import read
p=argparse.ArgumentParser();p.add_argument('--mpiexec',default='mpiexec');a=p.parse_args()
with tempfile.TemporaryDirectory(prefix='mpi_ic_regression_') as folder:
    root=Path(folder);rng=np.random.default_rng(42);n=32
    fields=[np.fft.rfftn(rng.normal(size=(n,n,n))).astype(np.complex64) for _ in range(3)]
    for f in fields:f[n//2]=0;f[:,n//2]=0;f[:,:,-1]=0
    project_fields(fields)
    paths=[]
    for c,f in zip('UVW',fields):
        path=root/(c+'.h5');paths.append(str(path))
        raw=np.empty((n,n,n+2),np.float32);raw[...,::2]=f.real;raw[...,1::2]=f.imag
        with h5py.File(path,'w') as h:h['u']=raw
    def launch(ranks,script,args):
        subprocess.run([a.mpiexec,'-n',str(ranks),sys.executable,str(ROOT/'tools'/script),*args],check=True,timeout=180)
    outputs=[]
    for ranks in (1,2,4):
        out=root/('r%d.h5'%ranks);outputs.append(out)
        launch(ranks,'mpi_prepare_ic.py',['32','48',*paths,'--output',str(out),'--reference-nss','512','--reference-res','1.35726','--tile','11','--symmetry','cubic','--normalisation','common'])
    reference,_=read(outputs[0])
    for out in outputs[1:]:
        got,_=read(out)
        for x,y in zip(got,reference):np.testing.assert_allclose(x,y,rtol=3e-7,atol=1e-4)
    for ranks in (2,4):
        out=root/('pdf%d'%ranks)
        launch(ranks,'mpi_reduced_pdf.py',[str(outputs[0]),'--output',str(out)])
        report=json.loads((out/'analysis_complete.json').read_text())
        for c,name in enumerate('uvw'):
            physical=np.fft.irfftn(reference[c],s=(48,)*3,axes=(0,1,2)).astype(np.float64)
            row=report['statistics'][c]
            np.testing.assert_allclose(row['variance'],physical.var(),rtol=1e-6)
            assert row['samples']==48**3 and abs(row['area']-1)<1e-12
            table=np.loadtxt(out/('PDF_'+name+'.csv'),delimiter=',',skiprows=1)
            edges=np.r_[table[:,0],table[-1,1]]
            # Float32 distributed FFT can move samples across bin boundaries.
            samples=(physical-physical.mean()).ravel();samples=np.clip(samples,edges[0],edges[-1])
            expected=np.histogram(samples,edges)[0]
            tolerance=2e-6*max(1.,np.max(abs(samples)))
            distance=np.min(abs(samples[:,None]-edges[None,:]),axis=1)
            assert np.sum(abs(expected-table[:,3]))<=2*np.count_nonzero(distance<tolerance)
        worker="""from mpi4py import MPI
import sys,numpy as np
sys.path.insert(0,sys.argv[1])
from mpi_reduced_pdf import physical_component
from reduced_ic import read
comm=MPI.COMM_WORLD
for c in range(3):
    local=physical_component(sys.argv[2],c,comm,MPI,1)
    parts=comm.gather(local,root=0)
    if comm.rank==0:
        fields,_=read(sys.argv[2]);n=fields[c].shape[0]
        expected=np.fft.irfftn(fields[c],s=(n,n,n),axes=(0,1,2))
        np.testing.assert_allclose(np.concatenate(parts,axis=1),expected,rtol=2e-5,atol=1e-6)
"""
        subprocess.run([a.mpiexec,'-n',str(ranks),sys.executable,'-c',worker,str(ROOT/'tools'),str(outputs[0])],check=True,timeout=90)
    print('PASS: 1/2/4-rank preparation and 2/4-rank full-grid PDFs against independent FFT')
