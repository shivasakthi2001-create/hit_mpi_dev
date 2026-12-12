"""Independent numerical tests and a tiny end-to-end N32 plotting fixture."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
import numpy as np
import h5py
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from plot_initial_conditions import spectral_component, analyze_component, isotropy, rebin, Field, vector_checks, run
from spectral_resize import resize
from reduced_ic import write_dataset, symmetrise
from cpu_project_ic import initialize


def fixture(root,n=32,target=16):
    root=Path(root);root.mkdir(exist_ok=True,parents=True)
    x,y,z=np.meshgrid(*(np.arange(n)*2*np.pi/n,)*3,indexing='ij')
    # Distinct means/components reveal ordering errors; analytic divergence is zero.
    physical=[.2+np.sin(y)+.3*np.cos(z),-.1+.7*np.cos(x)+.2*np.sin(z),.05+.9*np.sin(x)+.4*np.cos(y)]
    inputs=[]
    for c,f in zip('UVW',physical):
        path=root/f'source{c}.h5';inputs.append(path)
        with h5py.File(path,'w') as h:write_dataset(h,'u',np.fft.rfftn(f).astype(np.complex64))
    case=root/f'case_N{target}';case.mkdir()
    outputs=[case/f'ISO{target}{c}.cropped.h5' for c in 'UVW']
    resize(n,target,inputs,outputs,case/'resize_validation.json')
    initialize(outputs,case,.001,workers=2)
    symmetrise(case/'initial.projected-reduced.h5',case/'initial.symmetric-reduced.h5','planes',['x'],'none')
    return case,inputs,physical


class PlotTests(unittest.TestCase):
    def test_spectra_against_full_fft(self):
        n=32;rng=np.random.default_rng(42);u=rng.normal(size=(n,n,n))+.2
        half=np.fft.rfftn(u).astype(np.complex64)
        d=analyze_component(half,50,2,2*np.pi)
        full=np.fft.fftn(u);k=np.fft.fftfreq(n)*n
        kx,ky,kz=np.meshgrid(k,k,k,indexing='ij');shell=np.floor(np.sqrt(kx*kx+ky*ky+kz*kz)+.5).astype(int)
        expected=np.bincount(shell.ravel(),weights=(.5*abs(full)**2/n**6).ravel(),minlength=len(d['shell']))
        np.testing.assert_allclose(d['shell'],expected,rtol=3e-7,atol=1e-10)
        power=abs(full)**2/n**6;power[0,0,0]=0
        for axis in range(3):
            v=power.sum(axis=tuple(a for a in range(3) if a!=axis))
            folded=np.bincount(abs(k).astype(int),weights=v,minlength=n//2+1)/2
            np.testing.assert_allclose(d['directional'][:,axis],folded,rtol=3e-7,atol=1e-10)
        self.assertAlmostEqual(d['variance'],u.var(),places=6)
        self.assertAlmostEqual(np.sum(d['pdf']*np.diff(d['pdf_edges'])),1,places=12)
        np.testing.assert_allclose(d['middle'],u[:,:,n//2],rtol=1e-4,atol=1e-6)
        # Endpoint weights explicitly exercised by nonzero Nyquist coefficients.
        self.assertGreater(d['nyquist'],0)

    def test_rebin_isotropy_and_zero(self):
        edges=np.array([-2.,-1.,1.,3.]);pdf=np.array([.1,.3,.15]);new=np.linspace(-2,3,101)
        self.assertAlmostEqual(rebin(edges,pdf,new)@np.diff(new),1,places=12)
        k=np.arange(17.);long=20-k
        spectra=np.ones((17,3,3))*10
        for axis in range(3):spectra[:,axis,axis]=long
        np.testing.assert_allclose(isotropy(spectra,k)[1:-1],1)
        d=analyze_component(np.zeros((8,8,5),np.complex64),10,1,2*np.pi)
        self.assertEqual(d['variance'],0);self.assertEqual(d['parseval_error'],0)
        f=np.zeros((8,8,5),np.complex64);f[1,2,0]=1
        with self.assertRaises(ValueError):spectral_component(f)

    def test_end_to_end_and_resize(self):
        with tempfile.TemporaryDirectory() as tmp:
            case,inputs,physical=fixture(tmp,32,16)
            out=run(case,bins=32,workers=2)
            info=json.loads((out/'analysis_complete.json').read_text())
            self.assertEqual(len(info['figures']),26) # 5 stages, 3 figures each + 11 comparisons
            self.assertEqual(info['backend'].lower(),'agg')
            for name in info['figures']:self.assertGreater((out/name).stat().st_size,1000)
            checks=vector_checks(Field(inputs,'Original'),2*np.pi)
            expected_cov=np.cov(np.array([a.ravel() for a in physical]),bias=True)
            np.testing.assert_allclose(checks['covariance'],expected_cov,atol=1e-7)
            self.assertLess(checks['relative_divergence'],1e-7)
            ref=Field(inputs,'Reference',16); crop=Field([case/f'ISO16{c}.cropped.h5' for c in 'UVW'],'Crop')
            for c in range(3):
                np.testing.assert_array_equal(ref.component(c),crop.component(c))
            # Upsampling/identity mapping on analytic fixed Fourier modes.
            for nt in (32,48):
                f=Field(inputs,'Reference',nt).component(0)
                from scipy.fft import irfftn
                actual=irfftn(f,s=(nt,)*3)
                y=np.arange(nt)*2*np.pi/nt;z=y
                expected=.2+np.sin(y)[None,:,None]+.3*np.cos(z)[None,None,:]
                np.testing.assert_allclose(actual,np.broadcast_to(expected,actual.shape),atol=5e-7)
            # Component cache round trip without reading a source volume again.
            from plot_initial_conditions import cached_analysis
            original=Field(inputs,'Original');original.component=lambda c: (_ for _ in ()).throw(AssertionError('Cache miss'))
            cached_analysis(original,out/'cache',32,2,2*np.pi)
            with h5py.File(case/'initial.projected-reduced.h5','r+') as h:h['time'][0]=1
            with self.assertRaises(ValueError):Field([case/'initial.projected-reduced.h5'],'Bad restart')

if __name__=='__main__':unittest.main()
