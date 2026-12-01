import sys, itertools, unittest, tempfile, contextlib, io
import h5py
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from reflect_ic import project_cubic, metrics, CUBIC_PLANES, MIRRORS, mirror_slab, repair_hermitian_boundaries, run, read_field
from test_reflect_ic import ReflectionTests

class CubicTests(ReflectionTests):
    def physical_transform(self, physical, perm, signs):
        n=self.n
        coords=np.indices((n,n,n)); source=[None]*3
        for c in range(3): source[perm[c]]=(signs[c]*coords[c])%n
        return [signs[c]*physical[perm[c]][tuple(source)] for c in range(3)]

    def test_cubic_against_independent_48_physical_transforms(self):
        physical=[np.fft.irfftn(f,s=(self.n,)*3,axes=(0,1,2)) for f in self.f]
        expected=[np.zeros_like(f) for f in physical]
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((-1,1),repeat=3):
                for c,v in enumerate(self.physical_transform(physical,perm,signs)): expected[c]+=v/48
        actual=project_cubic([f.copy() for f in self.f])
        for a,e in zip(actual,expected): np.testing.assert_allclose(a,np.fft.rfftn(e),atol=4e-6)
        m=metrics(actual,CUBIC_PLANES)
        self.assertLess(m['relative_divergence'],1e-6)
        self.assertLessEqual(m['energy'],metrics(self.f,[])['energy'])
        for r in m['reflection_residuals'].values(): self.assertLess(r['total'],1e-6)
        np.testing.assert_allclose(m['component_second_moments'],[m['component_second_moments'][0]]*3,rtol=1e-6)
        for a,b in zip(actual,project_cubic([f.copy() for f in actual])): np.testing.assert_allclose(a,b,atol=4e-6)

    def test_diagonal_physical_mapping(self):
        physical=[np.fft.irfftn(f,s=(self.n,)*3,axes=(0,1,2)) for f in self.f]
        for plane,(perm,signs) in MIRRORS.items():
            expected=self.physical_transform(physical,perm,signs)
            for c in range(3):
                actual=np.stack([mirror_slab(self.f,plane,x,c) for x in range(self.n)])
                np.testing.assert_allclose(actual,np.fft.rfftn(expected[c]),atol=4e-6)

    def test_cubic_file_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            inputs=[]
            for c,f in enumerate(self.f):
                path=Path(d)/f'{c}.h5'; inputs.append(path)
                raw=np.empty((self.n,self.n,self.n+2),np.float32)
                raw[...,::2]=f.real; raw[...,1::2]=f.imag
                with h5py.File(path,'w') as h: h['u']=raw
            with contextlib.redirect_stdout(io.StringIO()):
                result=run(inputs,Path(d)/'out',normalisation='common',tag='_cubic',symmetry='cubic')
            fields=[read_field(Path(d)/'out'/f'ISO8{c}_cubic.h5') for c in 'UVW']
            measured=metrics(fields,CUBIC_PLANES)
            self.assertAlmostEqual(measured['energy']/result['before']['energy'],1,places=6)
            self.assertEqual(result['group_order'],48)
            for residual in measured['reflection_residuals'].values(): self.assertLess(residual['total'],1e-6)

    def test_boundary_roundoff_repair(self):
        self.f[2][1,2,0]+=1e-6j
        report=repair_hermitian_boundaries(self.f)
        self.assertLess(metrics(self.f,[])['hermitian_residual'],1e-12)
        self.assertTrue(all(v['relative_boundary_correction']<1e-5 for v in report.values()))

if __name__=='__main__': unittest.main()
