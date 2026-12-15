import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from mpi_compare_initial_conditions import run
from mpi_prepare_ic import Serial


class LegacyMpiComparisonTests(unittest.TestCase):
    def test_source_lowpass_reduced_figures_without_full_outputs(self):
        n = 8
        rng = np.random.default_rng(42)
        fields = [np.fft.rfftn(rng.normal(size=(n,n,n))).astype(np.complex64) for _ in range(3)]
        for f in fields:
            f[n//2] = 0
            f[:,n//2] = 0
            f[:,:,-1] = 0
        modes = np.fft.fftfreq(n)*n
        for x in range(1,n):
            if x == n//2:
                continue
            fields[0][x] = -(modes[:,None]*fields[1][x] + np.arange(n//2+1)[None,:]*fields[2][x])/modes[x]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            sources = []
            for i, f in enumerate(fields):
                path = root / f'{"uvw"[i]}.h5'
                raw = np.empty((n,n,n+2), np.float32)
                raw[...,::2] = f.real
                raw[...,1::2] = f.imag
                with h5py.File(path,'w') as h:
                    h['u'] = raw
                sources.append(str(path))
            reduced = root/'reduced.h5'
            with h5py.File(reduced,'w') as h:
                for name, f in [('v',fields[1]),('w',fields[2]),('u_kx0',fields[0][0])]:
                    raw = np.empty(f.shape[:-1]+(2*f.shape[-1],), np.float32)
                    raw[...,::2] = f.real
                    raw[...,1::2] = f.imag
                    h[name] = raw
                h['nu'] = [.001]
                h['time'] = [0.]
                h['n_file'] = [0]
            out = root/'comparison'
            args = SimpleNamespace(source=sources,reduced=str(reduced),output=str(out),
                                   source_n=n,target_n=n,bins=32,workers=1,
                                   length=2*np.pi,max_gib_per_rank=1)
            run(args, Serial(), None)
            result = json.loads((out/'analysis_complete.json').read_text())
            self.assertEqual(result['status'],'complete')
            for filename in ('EnergySpectrum_Sergio_vs_Cropped.png',
                             'EnergySpectrum_CommonRange.png',
                             'PDF_u_Common.png',
                             'VelocityMagnitude_LowPass_vs_Cropped.png',
                             'case_4_U_V_W_PDFs.png',
                             'case_4_directional_1.png'):
                self.assertGreater((out/filename).stat().st_size,1000)
            self.assertEqual(list(root.glob('ISO*')),[])


if __name__ == '__main__': unittest.main()
