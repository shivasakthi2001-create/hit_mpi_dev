import json
from pathlib import Path
import sys
import tempfile
import unittest
import h5py
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from select_mpi_ic import select
from test_publish_prepared_ic import CONFIG

class SelectMpiIcTests(unittest.TestCase):
    def make_case(self, root, status='validated'):
        source = root / 'initial-conditions' / 'case.projected-reduced.h5'
        source.parent.mkdir()
        n = 8
        res = 1.35726*n/512
        nu = ((np.sqrt(2)/3*n/res)**(4/3)*float(np.float32(1.0))**(-1/3))**-1
        report = dict(status=status,target_grid=n,reference_nss=512,reference_res=1.35726,RES=res,energy_in=1.0,nu=nu)
        with h5py.File(source, 'w') as h:
            h['v'] = np.zeros((n,n,n+2), np.float32)
            h['w'] = np.zeros((n,n,n+2), np.float32)
            h['u_kx0'] = np.zeros((n,n+2), np.float32)
            h['nu'] = np.float32(nu)
            h.attrs['initial_condition_metadata'] = json.dumps(report)
        source.with_suffix('.json').write_text(json.dumps(report))
        return source

    def test_select_and_backup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'run.conf').write_text(CONFIG)
            source=self.make_case(root)
            select(root,source)
            updated=(root/'run.conf').read_text()
            self.assertIn('NSS=8;',updated)
            self.assertIn('from="";',updated)
            self.assertIn('initial-conditions/case.projected-reduced.h5',updated)
            self.assertIn('time=100; max_steps=900; forcing=true;',updated)
            self.assertEqual(len(list(root.glob('run.conf.before_ic_*'))),1)
            self.assertEqual(next(root.glob('run.conf.before_ic_*')).read_text(),CONFIG)
            self.assertEqual(len(list((root/'initial-conditions').glob('*.h5'))),1)
    def test_reject_unvalidated_without_config_change(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'run.conf').write_text(CONFIG)
            source=self.make_case(root,'failed')
            with self.assertRaises(ValueError): select(root,source)
            self.assertEqual((root/'run.conf').read_text(),CONFIG)
            self.assertEqual(list(root.glob('run.conf.before_ic_*')),[])

if __name__ == '__main__': unittest.main()
