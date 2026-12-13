import sys, tempfile, unittest, itertools, json
from pathlib import Path
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from spectral_tiles import Source,active_tiles,axes_for,ReducedSource
from spectral_resize import expected_slab
from cpu_project_ic import project_fields
from reduced_ic import write_dataset,read,reconstruct
from reflect_ic import repair_hermitian_boundaries,project,project_cubic
from mpi_prepare_ic import prepare,parser,Serial
from mpi_reduced_pdf import physical_component

class DistributedPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.root=Path(cls.tmp.name);cls.paths=[]
        rng=np.random.default_rng(128);n=32
        cls.original=[np.fft.rfftn(rng.normal(size=(n,n,n))).astype(np.complex64) for c in range(3)]
        for f in cls.original:f[n//2]=0;f[:,n//2]=0;f[:,:,-1]=0
        project_fields(cls.original);repair_hermitian_boundaries(cls.original)
        for c,f in zip('UVW',cls.original):
            p=cls.root/(c+'.h5');cls.paths.append(p)
            with h5py.File(p,'x') as h:write_dataset(h,'u',f)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()
    def reference(self,n,sym):
        fields=[]
        for path in self.paths:
            with h5py.File(path) as h:
                raw=np.stack([expected_slab(h['u'],32,n,x) for x in range(n)])
                fields.append((raw[...,::2]+1j*raw[...,1::2]).astype(np.complex64))
        project_fields(fields);repair_hermitian_boundaries(fields)
        fields=reconstruct(fields[1],fields[2],fields[0][0])
        if sym=='cubic':project_cubic(fields)
        elif sym!='none':project(fields,list(sym))
        return fields
    def test_tiled_matches_existing_resize_projection_symmetry(self):
        for n,sym in [(16,'none'),(32,'none'),(48,'none'),(32,'x'),(32,'y'),(32,'z'),(32,'xy'),(32,'xz'),(32,'yz'),(32,'xyz'),(32,'cubic'),(48,'cubic')]:
            with self.subTest(n=n,sym=sym):
                source=Source(self.paths,32,n);actual=np.zeros((3,n,n,n//2+1),np.complex64)
                for box in active_tiles(32,n,11):
                    x,X,y,Y,z,Z=box;actual[:,x:X,y:Y,z:Z]=source.evaluate(axes_for(box,n),sym)
                source.close();expected=np.array(self.reference(n,sym))
                relative=np.linalg.norm((actual-expected).ravel())/np.linalg.norm(expected.ravel())
                self.assertLess(relative,3e-7)
    def test_direct_output_pdf_and_no_intermediates(self):
        out=self.root/'reduced.h5'
        a=parser().parse_args(['32','32',*map(str,self.paths),'--output',str(out),'--reference-nss','512','--reference-res','1.35726','--symmetry','xyz','--normalisation','common','--tile','16','--serial'])
        prepare(a,Serial(),None)
        f,nu=read(out)
        with h5py.File(out) as h:
            self.assertEqual(set(h),{'v','w','u_kx0','nu','time','n_file'})
            self.assertIsNotNone(h['v'].chunks)
        report=json.loads(out.with_suffix('.json').read_text());self.assertLess(max(report['symmetry_generator_residuals']),1e-6)
        self.assertAlmostEqual(report['energy'],report['energy_before_symmetry'],places=6)
        for c in range(3):
            physical=physical_component(out,c,Serial(),None,1)
            expected=np.fft.irfftn(f[c],s=(32,32,32),axes=(0,1,2))
            np.testing.assert_allclose(physical,expected,rtol=2e-5,atol=1e-6)
        with self.assertRaises(FileExistsError):prepare(a,Serial(),None)
        self.assertFalse(any(self.root.glob('ISO*.h5')))
    def test_sparse_upscale_and_pdf_budget(self):
        from mpi_reduced_pdf import run as pdf_run,parser as pdf_parser
        out=self.root/'sparse.h5'
        a=parser().parse_args(['32','256',*map(str,self.paths),'--output',str(out),'--reference-nss','512','--reference-res','1.35726','--tile','16','--serial'])
        prepare(a,Serial(),None)
        report=json.loads(out.with_suffix('.json').read_text())
        self.assertLess(report['stored_dataset_bytes'],report['logical_dataset_bytes']/10)
        with h5py.File(out) as h:self.assertTrue(np.all(h['v'][100:102,100:102,:]==0))
        args=pdf_parser().parse_args([str(out),'--output',str(self.root/'pdf'),'--max-gib-per-rank','0.001','--serial'])
        with self.assertRaises(MemoryError):pdf_run(args,Serial(),None)
        self.assertFalse((self.root/'pdf').exists())

    def test_signed_mode_read(self):
        source=Source(self.paths,32,32)
        axes=[np.array([-3,0,2]),np.array([4,-2,0]),np.array([-4,0,3])]
        got=source.raw(axes);full=[np.fft.fftn(np.fft.irfftn(f,s=(32,32,32),axes=(0,1,2))) for f in self.original]
        expected=np.array([f[np.ix_(*(a%32 for a in axes))] for f in full])
        np.testing.assert_allclose(got,expected,atol=1e-4,rtol=2e-6);source.close()

if __name__=='__main__':unittest.main()
