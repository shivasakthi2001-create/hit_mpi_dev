"""Create small C-order HDF5 fixtures for tools/matlab/iccheck/test_iccheck.m."""
import sys
from pathlib import Path
import numpy as np
import h5py
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from reflect_ic import project
from reduced_ic import write_dataset
root = Path(sys.argv[1]); root.mkdir(parents=True, exist_ok=True)
n, t = 16, 8
k = np.fft.fftfreq(n)*n
K = np.meshgrid(k, k, np.arange(n//2+1), indexing='ij')
kk = sum(q*q for q in K)
rng = np.random.default_rng(15)
f = [np.fft.rfftn(rng.normal(size=(n,n,n))) for _ in range(3)]
dot = sum(K[i]*f[i] for i in range(3))
f = [((f[i]-K[i]*dot/np.where(kk==0,1,kk))*(kk>0)*
      (abs(K[0])<n/2)*(abs(K[1])<n/2)*(K[2]<n/2)).astype('complex64') for i in range(3)]
idx = np.r_[np.arange(t//2), np.arange(n-t//2,n)]
g = [a[np.ix_(idx,idx,np.arange(t//2+1))].copy()*(t/n)**3 for a in f]
for a in g:
    a[t//2,:,:]=0; a[:,t//2,:]=0; a[:,:,-1]=0
for prefix, fields in [('source',f),('crop',g)]:
    for c,a in zip('UVW',fields):
        with h5py.File(root/f'{prefix}{c}.h5','w') as h:
            write_dataset(h,'u',a)
# Projection replaces list entries: pass a separate list, preserving raw crop.
for filename, fields in [('reduced.h5',g),('symmetric.h5',project([a.copy() for a in g],['x']))]:
    with h5py.File(root/filename,'w') as h:
        write_dataset(h,'v',fields[1]); write_dataset(h,'w',fields[2])
        write_dataset(h,'u_kx0',fields[0][0])
        h['time']=[0.]; h['n_file']=[0]; h['nu']=[.001]
print(root)

# Additional upsample and identity cases use the production streamed resizer.
from spectral_resize import resize
for nt in (16,32):
    resize(16,nt,[root/f'source{c}.h5' for c in 'UVW'],
           [root/f'resize{nt}{c}.h5' for c in 'UVW'])
