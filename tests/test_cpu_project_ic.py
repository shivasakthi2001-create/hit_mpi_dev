import sys
import tempfile
import unittest
from pathlib import Path
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from cpu_project_ic import initialize, project_fields
from reduced_ic import read, write_dataset

class CpuProjectionTests(unittest.TestCase):
    def fields(self,n=32):
        rng=np.random.default_rng(16)
        f=[np.fft.rfftn(rng.normal(size=(n,n,n))).astype('complex64') for _ in range(3)]
        for a in f:
            a[n//2]=0; a[:,n//2]=0; a[:,:,-1]=0
        return f

    def test_formula_parallel_and_roundtrip(self):
        f=self.fields(); n=32
        k=np.fft.fftfreq(n)*n
        ks=np.meshgrid(k,k,np.arange(n//2+1),indexing='ij')
        kk=sum(v*v for v in ks); safe=np.where(kk==0,1,kk)
        dot=sum(v*a.astype('complex128') for v,a in zip(ks,f))
        mask=np.floor(np.sqrt(kk)+.5)<=np.sqrt(2)/3*n
        expected=[(a-v*dot/safe)*mask for v,a in zip(ks,f)]
        for a in expected: a[0,0,0]=0
        one=project_fields([a.copy() for a in f],1)
        many=project_fields([a.copy() for a in f],3)
        for a,b,e in zip(one,many,expected):
            np.testing.assert_array_equal(a,b)
            np.testing.assert_allclose(a,e,rtol=3e-5,atol=8e-5)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); paths=[]
            for c,a in zip('UVW',f):
                path=root/(c+'.h5'); paths.append(path)
                with h5py.File(path,'x') as h: write_dataset(h,'u',a)
            out=root/'out'; m=initialize(paths,out,.001,3)
            self.assertLess(m['reconstruction_error']['relative_l2'],1e-6)
            self.assertLess(m['after']['relative_divergence'],1e-6)
            self.assertLess(m['after']['energy'],m['before']['energy'])
            loaded,nu=read(out/'initial.projected-reduced.h5')
            self.assertEqual(nu,.001)
            with h5py.File(out/'initial.projected-reduced.h5') as h:
                self.assertEqual(set(h),{'v','w','u_kx0','nu','time','n_file'})
                self.assertEqual(h['u_kx0'].shape,(32,34))
                self.assertEqual(h['time'][0],0)
            with self.assertRaises(FileExistsError): initialize(paths,out,.001,1)
            with self.assertRaises(ValueError): initialize(paths,root/'bad',-1,1)

    def test_mean_and_cutoff(self):
        n=32
        f=[np.zeros((n,n,n//2+1),np.complex64) for _ in range(3)]
        for a in f: a[0,0,0]=100
        # Divergence-free y component on kx axis: shell 15 retained, shell 16 removed.
        f[1][15,0,0]=2; f[1][-15,0,0]=2
        # (12,12,0) lies beyond rounded radial cutoff, below component Nyquist.
        f[2][12,12,0]=3; f[2][-12,-12,0]=3
        project_fields(f,3)
        for a in f: self.assertEqual(a[0,0,0],0)
        self.assertEqual(f[1][15,0,0],2)
        self.assertEqual(f[2][12,12,0],0)
        again=project_fields([a.copy() for a in f],1)
        for a,b in zip(f,again): np.testing.assert_array_equal(a,b)

    def test_invalid_input(self):
        f=self.fields()
        for w in (0,-1):
            with self.assertRaises(ValueError): project_fields(f,w)
        f[0][1,1,1]=np.nan
        with self.assertRaises(ValueError): project_fields(f,2)

if __name__=='__main__': unittest.main()
