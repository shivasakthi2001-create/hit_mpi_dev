import sys,tempfile,unittest,json
from pathlib import Path
import h5py,numpy as np
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from reduced_spectral_diagnostics import collect,plot,local_slopes
from plot_initial_conditions import spectral_component,vector_checks
from cpu_project_ic import project_fields
from reduced_ic import write_dataset,read
from reflect_ic import repair_hermitian_boundaries
from mpi_prepare_ic import Serial

class ReducedDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.path=self.root/'ic.h5';n=32
        rng=np.random.default_rng(763)
        fields=[np.fft.rfftn(rng.normal(size=(n,n,n))).astype(np.complex64) for _ in range(3)]
        for f in fields:f[n//2]=0;f[:,n//2]=0;f[:,:,-1]=0
        project_fields(fields);repair_hermitian_boundaries(fields)
        # Nonzero means exercise total/fluctuation separation.
        for c in range(3):fields[c][0,0,0]=(c+1)*n**3*.1
        with h5py.File(self.path,'w') as h:
            write_dataset(h,'v',fields[1]);write_dataset(h,'w',fields[2]);write_dataset(h,'u_kx0',fields[0][0])
            h['nu']=[.001];h['time']=[0.];h['n_file']=[0]
    def tearDown(self):self.tmp.cleanup()
    def test_reference_spectra_moments_and_scales(self):
        fields,nu=read(self.path);parts=[spectral_component(f) for f in fields];vector=vector_checks(SimpleNamespace(n=32,paths=[],slab=lambda hs,c,x:fields[c][x]),2*np.pi)
        for tile in (7,32):
            got=collect(self.path,Serial(),None,tile)
            np.testing.assert_allclose(got['shell'],sum(p['shell'] for p in parts),rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(got['directional'],np.stack([p['directional'] for p in parts],axis=-1),rtol=1e-12,atol=1e-14)
            np.testing.assert_allclose(got['report']['component_variances'],[p['variance'] for p in parts],rtol=1e-12)
            np.testing.assert_allclose(got['report']['covariance'],vector['covariance'],rtol=1e-10,atol=1e-12)
            self.assertAlmostEqual(got['report']['epsilon'],2*nu*vector['enstrophy'],places=12)
            physical=[np.fft.irfftn(f,s=(32,)*3,axes=(0,1,2)) for f in fields]
            np.testing.assert_allclose(got['report']['means'],[f.mean() for f in physical],atol=1e-7)
    def test_figures_and_power_law(self):
        data=collect(self.path,Serial(),None,16);result=plot(data,self.root/'graphs')
        self.assertEqual(len(result['images']),15)
        for name in result['images']:self.assertGreater((self.root/'graphs'/name).stat().st_size,1000)
        k=np.arange(1,30.);s,q=local_slopes(k,k**(-5/3));np.testing.assert_allclose(s[2:-2],-5/3,atol=1e-12);np.testing.assert_allclose(q[2:-2],1)
    def test_bad_field_rejected(self):
        with h5py.File(self.path,'r+') as h:h['v'][0,2,2]=np.nan
        with self.assertRaises(ValueError):collect(self.path,Serial(),None,16)

if __name__=='__main__':unittest.main()
