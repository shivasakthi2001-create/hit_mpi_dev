import sys
import unittest
import tempfile
from pathlib import Path
import itertools
import numpy as np
import h5py
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from reflect_ic import reflect, project, metrics, run, read_field

class ReflectionTests(unittest.TestCase):
    def setUp(self):
        self.n=8
        rng=np.random.default_rng(42)
        fields=[np.fft.rfftn(rng.normal(size=(8,8,8))) for _ in range(3)]
        k=np.fft.fftfreq(8)*8
        ks=np.meshgrid(k,k,np.arange(5),indexing='ij')
        kk=sum(v*v for v in ks); kk[0,0,0]=1
        dot=sum(v*f for v,f in zip(ks,fields))
        for c in range(3):
            fields[c]-=ks[c]*dot/kk
            fields[c][4,:,:]=0; fields[c][:,4,:]=0; fields[c][:,:,4]=0
            fields[c][0,0,0]=0
        self.f=[f.astype(np.complex64) for f in fields]
    def test_reflection_and_physical_equivalence(self):
        for p in 'xyz':
            axis='xyz'.index(p)
            for c,f in enumerate(self.f):
                np.testing.assert_array_equal(reflect(reflect(f,p,c),p,c),f)
                physical=np.fft.irfftn(f.astype(np.complex128),s=(8,8,8),axes=(0,1,2))
                expected=np.take(physical,(-np.arange(8))%8,axis=axis)
                if c==axis: expected=-expected
                np.testing.assert_allclose(reflect(f,p,c),np.fft.rfftn(expected),atol=3e-6)
    def test_all_plane_combinations(self):
        energy=metrics(self.f,[])['energy']
        for length in (1,2,3):
            for planes in itertools.combinations('xyz',length):
                fs=project([f.copy() for f in self.f],planes)
                m=metrics(fs,planes)
                self.assertLessEqual(m['energy'],energy*(1+1e-7))
                self.assertLess(m['relative_divergence'],1e-6)
                self.assertLess(m['hermitian_residual'],1e-6)
                for residual in m['reflection_residuals'].values(): self.assertLess(residual['total'],1e-7)
                again=project([f.copy() for f in fs],planes)
                reverse=project([f.copy() for f in self.f],planes[::-1])
                for a,b,c in zip(fs,again,reverse):
                    np.testing.assert_array_equal(a,b)
                    np.testing.assert_allclose(a,c,atol=2e-6)
    def test_detect_perturbation(self):
        fs=project([f.copy() for f in self.f],['x'])
        fs[0]+=self.f[0]*np.float32(.01)
        self.assertGreater(metrics(fs,['x'])['reflection_residuals']['x']['total'],1e-4)
    def test_file_roundtrip_common_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            inputs=[]
            for c,f in enumerate(self.f):
                p=Path(temp)/f'{c}.h5'; inputs.append(p)
                raw=np.empty((8,8,10),np.float32); raw[...,::2]=f.real; raw[...,1::2]=f.imag
                with h5py.File(p,'w') as h: h['u']=raw
            out=Path(temp)/'out'
            m=run(inputs,out,['x','z'],'common','_xz')
            self.assertAlmostEqual(m['after']['energy']/m['before']['energy'],1,places=6)
            reloaded=[read_field(out/f'ISO8{c}_xz.h5') for c in 'UVW']
            self.assertLess(metrics(reloaded,['x','z'])['reflection_residuals']['z']['total'],1e-7)
            with self.assertRaises(FileExistsError): run(inputs,out)
            with self.assertRaises(ValueError): run(inputs,Path(temp)/'bad',['x','x'])
if __name__=='__main__': unittest.main()
