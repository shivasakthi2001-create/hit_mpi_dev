"""CPU schema/reconstruction tests; not a substitute for dev CUDA/MPI regression."""
import itertools
from pathlib import Path
import sys
import tempfile
import unittest
import h5py
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from reduced_ic import read, write_dataset, validate, symmetrise, reconstruct, check
from prepare_crop_reduce import prepare


class ReducedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n=32
        rng=np.random.default_rng(2026)
        fields=[np.fft.rfftn(rng.normal(size=(n,n,n))) for _ in range(3)]
        k=np.fft.fftfreq(n)*n
        ks=np.meshgrid(k,k,np.arange(n//2+1),indexing='ij')
        kk=sum(x*x for x in ks); kk[0,0,0]=1
        dot=sum(x*f for x,f in zip(ks,fields))
        for c in range(3):
            fields[c]-=ks[c]*dot/kk
            fields[c][kk>100]=0
            fields[c][0,0,0]=0
        cls.fields=[f.astype(np.complex64) for f in fields]

    def write(self,path, reduced=True):
        with h5py.File(path,'x') as h:
            for name,f in zip(('u','v','w'),self.fields):
                write_dataset(h,'u_kx0' if name=='u' and reduced else name,f[0] if name=='u' and reduced else f)
            h['nu']=np.array([.001]);h['time']=np.array([0.]);h['n_file']=np.array([0],np.uint32)
            h['forcing']=np.array([999]) # Must not survive a new experiment.

    def test_full_reduced_validation_and_plane(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); full=root/'full.h5'; reduced=root/'reduced.h5'
            self.write(full,False);self.write(reduced)
            result=validate(full,reduced,root/'validation.json')
            self.assertLess(result['reconstruction_error']['relative_l2'],1e-6)
            fields,_=read(reduced)
            np.testing.assert_array_equal(fields[0][0],self.fields[0][0])
            self.assertGreater(np.linalg.norm(fields[0][0]),0)
            self.assertLess(check(fields)['relative_divergence'],1e-6)
            with self.assertRaises(FileExistsError): validate(full,reduced,root/'validation.json')

    def test_all_symmetries_survive_saved_reconstruction(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); source=root/'input.h5';self.write(source)
            cases=[('planes',p) for count in (1,2,3) for p in itertools.combinations('xyz',count)]
            cases.append(('cubic',()))
            for index,(kind,planes) in enumerate(cases):
                for norm in ('none','common'):
                    output=root/f'{index}_{norm}.h5'
                    m=symmetrise(source,output,kind,planes,norm)
                    self.assertTrue(all(r['total']<1e-6 for r in m['reduced_reconstruction']['reflection_residuals'].values()))
                    if norm=='common':self.assertAlmostEqual(m['reduced_reconstruction']['energy']/m['before']['energy'],1,places=6)
                    else:self.assertLessEqual(m['after']['energy'],m['before']['energy']*(1+1e-6))
                    with h5py.File(output,'r') as h:
                        self.assertNotIn('forcing',h);self.assertNotIn('u',h)
                        self.assertEqual(h['u_kx0'].shape,(32,34))
                        self.assertEqual(h['n_file'][0],0)
                    with self.assertRaises(FileExistsError):symmetrise(source,output,kind,planes,norm)

    def test_reject_invalid_and_incomplete_input(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);source=root/'input.h5';self.write(source)
            for kind,planes in [('planes',()),('planes',('x','x')),('cubic',('x',))]:
                with self.assertRaises(ValueError):symmetrise(source,root/'out.h5',kind,planes)
            with h5py.File(source,'a') as h:h['v'][2,2,2]=np.nan
            with self.assertRaises(ValueError):symmetrise(source,root/'bad.h5','planes',('x',))
            self.assertFalse((root/'bad.h5').exists())
            with self.assertRaises(ValueError):reconstruct(self.fields[1],self.fields[2],self.fields[0][0,:2])

    def test_preparation_is_separate_and_zero_step(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);inputs=[]
            for c in 'UVW':
                p=root/f'{c}.h5';inputs.append(p)
                with h5py.File(p,'x') as h:h.create_dataset('u',shape=(64,64,66),dtype='f4')
            out=prepare(64,32,2.0,inputs,root/'conversion')
            text=(out/'run.conf').read_text()
            for token in ['max_steps = 0','symmetry = "direct"','forcing = false',
                          'initial.projected-reduced.h5','initialized_full.h5','from = ""']:
                self.assertIn(token,text)
            self.assertNotIn('read: { file',text)
            with self.assertRaises(FileExistsError):prepare(64,32,2.,inputs,out)
            self.assertTrue(prepare(64,64,2.,inputs,root/'identity').is_dir())
            with self.assertRaises(ValueError):prepare(64,32,float('nan'),inputs,root/'bad')


if __name__=='__main__':unittest.main()
