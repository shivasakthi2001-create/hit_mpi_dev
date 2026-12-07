import json
from pathlib import Path
import sys
import tempfile
import unittest
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from spectral_resize import resize, validate_outputs
from reduced_ic import write_dataset, symmetrise
from prepare_crop_reduce import prepare

class ResizeTests(unittest.TestCase):
    def setup_fields(self,root,n=32):
        rng=np.random.default_rng(101)
        k=np.fft.fftfreq(n)*n
        ks=np.meshgrid(k,k,np.arange(n//2+1),indexing='ij'); kk=sum(v*v for v in ks)
        f=[np.fft.rfftn(rng.normal(size=(n,n,n))) for _ in range(3)]
        dot=sum(ks[c]*f[c] for c in range(3)); safe=np.where(kk==0,1,kk)
        f=[((f[c]-ks[c]*dot/safe)*(kk<36)*(kk>0)).astype('complex64') for c in range(3)]
        paths=[]
        for c,a in zip('UVW',f):
            p=root/f'{c}.h5';paths.append(p)
            with h5py.File(p,'x') as h:write_dataset(h,'u',a)
        return paths,f

    def test_down_up_identity_mapping_energy_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);inputs,f=self.setup_fields(root)
            baseline=sum(np.mean(np.fft.irfftn(a,s=(32,32,32),axes=(0,1,2))**2)/2 for a in f)
            for nt in (16,32,48,64):
                out=[root/f'{nt}{c}.h5' for c in 'UVW']
                result=resize(32,nt,inputs,out,root/f'{nt}.json')
                self.assertAlmostEqual(result['target_metrics']['energy']/baseline,1,places=6)
                for path,a in zip(out,f):
                    with h5py.File(path) as h:r=h['u'][:]; b=r[...,::2]+1j*r[...,1::2]
                    # Independent source-to-target indexing, including absent modes.
                    expected=np.zeros_like(b)
                    for x,kx in enumerate((np.fft.fftfreq(32)*32).astype(int)):
                        for y,ky in enumerate((np.fft.fftfreq(32)*32).astype(int)):
                            for z in range(17):
                                if max(abs(kx),abs(ky),z)<min(32,nt)//2:
                                    expected[kx%nt,ky%nt,z]=a[x,y,z]*np.float32((nt/32)**3)
                    np.testing.assert_array_equal(b,expected)
                    if nt==64:
                        np.testing.assert_allclose(np.fft.irfftn(b,s=(nt,nt,nt),axes=(0,1,2))[::2,::2,::2],np.fft.irfftn(a,s=(32,32,32),axes=(0,1,2)),atol=1e-7)
            restored=[root/f'back{c}.h5' for c in 'UVW']
            resize(64,32,[root/f'64{c}.h5' for c in 'UVW'],restored)
            for source,target in zip(inputs,restored):
                with h5py.File(source) as a,h5py.File(target) as b:np.testing.assert_array_equal(a['u'][:],b['u'][:])

    def test_parallel_matches_serial(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); inputs,_=self.setup_fields(root)
            for nt in (16,32,48):
                serial=[root/f's{nt}{c}.h5' for c in 'UVW']
                parallel=[root/f'p{nt}{c}.h5' for c in 'UVW']
                a=resize(32,nt,inputs,serial)
                b=resize(32,nt,inputs,parallel,workers=3)
                self.assertEqual(b['cpu_workers'],3)
                extra=validate_outputs(32,nt,inputs,parallel,workers=4)
                self.assertEqual(extra['relative_mapping_error'],0.0)
                for x,y in zip(serial,parallel):
                    with h5py.File(x) as f,h5py.File(y) as g:
                        np.testing.assert_array_equal(f['u'][:],g['u'][:])
                for key in a['target_metrics']:
                    np.testing.assert_allclose(a['target_metrics'][key],b['target_metrics'][key],rtol=1e-12,atol=1e-15)
            for workers in (0,-1):
                with self.assertRaises(ValueError):
                    resize(32,16,inputs,[root/f'bad{c}.h5' for c in 'UVW'],workers=workers)
            with h5py.File(parallel[0],'a') as h:h['u'][1,1,2]+=10
            with self.assertRaises(ValueError):
                validate_outputs(32,48,inputs,parallel,root/'bad.json',workers=3)
            self.assertFalse((root/'bad.json').exists())
            with h5py.File(inputs[0],'a') as h:h['u'][16,0,0]=1
            with self.assertRaises(ValueError):
                resize(32,64,inputs,[root/f'nyquist{c}.h5' for c in 'UVW'],workers=3)
            self.assertFalse((root/'nyquistU.h5').exists())

    def test_validate_only_preserves_files_and_rejects_bad_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); inputs,_=self.setup_fields(root)
            outputs=[root/f'out{c}.h5' for c in 'UVW']
            resize(32,16,inputs,outputs)
            before=[p.read_bytes() for p in outputs]
            result=validate_outputs(32,16,inputs,outputs,root/'check.json')
            self.assertEqual(result['status'],'validated')
            self.assertEqual(before,[p.read_bytes() for p in outputs])
            with h5py.File(outputs[0],'a') as h:h['u'][1,1,2]+=10
            with self.assertRaises(ValueError):validate_outputs(32,16,inputs,outputs,root/'bad.json')
            self.assertFalse((root/'bad.json').exists())

    def test_fixed_viscosity_configuration_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);inputs,_=self.setup_fields(root)
            nu=[]
            for nt in (16,32,48,64):
                out=prepare(32,nt,'auto',inputs,root/f'cfg{nt}',1.,512,1.35726)
                m=json.loads((out/'preparation.json').read_text());nu.append(m['nominal_viscosity'])
                self.assertAlmostEqual(m['RES'],1.35726*nt/512)
                self.assertIn(format(m['RES'],'.17g'),(out/'run.conf').read_text())
            np.testing.assert_allclose(nu,nu[0],rtol=1e-14)
            with self.assertRaises(ValueError):prepare(32,64,'auto',inputs,root/'bad')
            with self.assertRaises(ValueError):prepare(32,63,'auto',inputs,root/'bad',1.,512,1.35726)
            with h5py.File(inputs[0],'a') as h:h['u'][16,0,0]=1
            with self.assertRaises(ValueError):resize(32,64,inputs,[root/f'bad{c}.h5' for c in 'UVW'])
            self.assertFalse((root/'badU.h5').exists())

    def test_resize_to_reduced_symmetry(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);inputs,_=self.setup_fields(root)
            for nt in (16,48):
                paths=[root/f'{nt}{c}.h5' for c in 'UVW'];resize(32,nt,inputs,paths)
                arrays=[]
                for p in paths:
                    with h5py.File(p) as h:r=h['u'][:];arrays.append(r[...,::2]+1j*r[...,1::2])
                source=root/f'reduced{nt}.h5'
                with h5py.File(source,'x') as h:
                    write_dataset(h,'v',arrays[1]);write_dataset(h,'w',arrays[2]);write_dataset(h,'u_kx0',arrays[0][0])
                    h['nu']=[.001];h['time']=[0.];h['n_file']=[0]
                for kind,planes in [('planes',('x',)),('cubic',())]:
                    m=symmetrise(source,root/f'sym{nt}{kind}.h5',kind,planes,'common')
                    self.assertAlmostEqual(m['reduced_reconstruction']['energy']/m['before']['energy'],1,places=6)

if __name__=='__main__':unittest.main()
