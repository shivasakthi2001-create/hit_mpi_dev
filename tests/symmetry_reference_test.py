"""Compare the distributed direct repair with an independent NumPy projection.
Run in a GPU allocation: python3 tests/symmetry_reference_test.py EXE TEMPLATE OUT
Requires NumPy and the HDF5 h5dump tool; does not modify initial fields.
"""
# Isolate startup repair with zero integration steps. A legacy-start output
# supplies the loaded/dealiased/projected reference before any direct repair.
from pathlib import Path
import subprocess,sys,re,json
import numpy as np
exe=Path(sys.argv[1]).resolve();template=Path(sys.argv[2]).read_text();root=Path(sys.argv[3]).resolve();root.mkdir(parents=True,exist_ok=True)
n=int(re.search(r'NSS\s*=\s*(\d+)',template).group(1));partner=(-np.arange(n))%n

# Separate roots keep the untouched reference and every MPI decomposition.
def run(name,method,ranks):
 d=root/name;d.mkdir();s=template
 s=re.sub(r'root\s*=\s*"[^"]*";', 'root = "'+str(d/'result')+'";',s)
 s=re.sub(r'max_steps\s*=\s*\d+;','max_steps = 0;',s)
 s=s.replace('forcing_method = "alvelius"','forcing_method = "negative_damping"')
 s=re.sub(r'symmetry\s*=\s*"[^"]*";',f'symmetry = "{method}";',s)
 (d/'run.conf').write_text(s)
 with (d/'solver.log').open('w') as f:subprocess.run(['mpirun','--bind-to','none','--oversubscribe','-np',str(ranks),str(exe)],cwd=d,stdout=f,stderr=subprocess.STDOUT,check=True)
 return d/'result/raw/fields/final/velocity.h5'
# h5dump writes native float bytes; view adjacent real/imaginary values as
# complex64 in the solver [kx][ky][kz>=0] storage layout.
def read(file,key):
 binary=root/(file.parents[3].name+'-'+key+'.bin')
 subprocess.run(['h5dump','-d',key,'-b','NATIVE','-o',str(binary),str(file)],stdout=subprocess.DEVNULL,check=True)
 return np.fromfile(binary,np.float32).view(np.complex64).reshape(n,n,n//2+1)
legacy=run('unrepaired','legacy',2)
report={}
for ranks in [1,2,4]:
 direct=run('repaired-'+str(ranks),'direct',ranks);report[str(ranks)]={}
 for key in ['u','v','w']:
  before=read(legacy,key);after=read(direct,key);expected=before.copy()
  # Build an independent NumPy pair average from ORIGINAL values, including
  # wraparound partners split over MPI slabs. No FFT-based repair is used.
  plane=before[:,:,0];expected[:,:,0]=np.float32(.5)*plane+np.float32(.5)*np.conj(plane[np.ix_(partner,partner)])
  expected[0,0,0]=0
  err=float(np.max(np.abs(after-expected)))
  defect=float(np.max(np.abs(after[:,:,0]-np.conj(after[:,:,0][np.ix_(partner,partner)]))))
  assert np.array_equal(after,expected),(ranks,key,err)
  assert defect==0,(ranks,key,defect)
  # The retained spectral cutoff must leave the stored Nyquist plane empty.
  assert np.count_nonzero(after[:,:,-1])==0
  report[str(ranks)][key]={'max_reference_error':err,'max_symmetry_defect':defect}
print(json.dumps(report,indent=2));(root/'reference-results.json').write_text(json.dumps(report,indent=2))
print('DIRECT_SYMMETRY_REFERENCE_PASSED')
