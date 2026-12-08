import json
from pathlib import Path
import sys
import tempfile
import unittest
import h5py
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from publish_prepared_ic import publish, patch_config

CONFIG='''application: {
# NSS = 999; read: { file = "wrong"; };
NSS=512; RES=1.35726; energy_in=1.0;
time=100; max_steps=900; forcing=true;
read: { file="old.h5"; };
restart: { from="old-checkpoint.h5"; counter_file="clock"; };
output: { root="results"; };
};
'''

class PublishTests(unittest.TestCase):
    def setup_case(self,root,symmetry='none'):
        (root/'run.conf').write_text(CONFIG)
        case=root/'initial-conditions'/'resized_N8_test'; case.mkdir(parents=True)
        (case/'validation.json').write_text(json.dumps({'reconstruction_error':{'relative_l2':1e-8}}))
        nu=.001
        (case/'preparation.json').write_text(json.dumps({'target_grid':8,'nominal_viscosity':nu,'energy_in':1.,'RES':.02}))
        name='initial.projected-reduced.h5' if symmetry=='none' else 'initial.symmetric-reduced.h5'
        with h5py.File(case/name,'w') as h:
            h['v']=np.zeros((8,8,10),np.float32);h['w']=np.zeros((8,8,10),np.float32)
            h['u_kx0']=np.zeros((8,10),np.float32);h['nu']=[nu]
            h.attrs['initial_condition_metadata']=json.dumps({'symmetry':'planes','planes':['x','y'],
                'normalisation':'common','reconstruction_error':{'relative_l2':1e-8},
                'reduced_reconstruction':{'reflection_residuals':{'x':{'total':0},'y':{'total':0}}}})
        return case

    def test_publish_update_and_backup(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);case=self.setup_case(root)
            r=publish(case,root)
            self.assertTrue(Path(r['reduced_file']).exists())
            self.assertIn('ISO8_no_symmetry_',r['reduced_file'])
            self.assertEqual(Path(r['configuration_backup']).read_text(),CONFIG)
            text=(root/'run.conf').read_text()
            self.assertIn('NSS=8;',text);self.assertIn('from="";',text)
            self.assertIn('time=100; max_steps=900; forcing=true;',text)
            self.assertIn('# NSS = 999;',text)
            self.assertTrue((case/'initial.projected-reduced.h5').exists())
            with self.assertRaises(FileExistsError):publish(case,root)
            self.assertFalse((root/'.ic-publication.lock').exists())

    def test_symmetry_and_optout(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);case=self.setup_case(root,'xy')
            with self.assertRaises(ValueError):publish(case,root,'x','common')
            r=publish(case,root,'xy','common',False)
            self.assertIn('_symmetry_xy_common_',r['reduced_file'])
            self.assertEqual((root/'run.conf').read_text(),CONFIG)

    def test_local_nu_and_refuse_collision(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);case=self.setup_case(root);(case/'preparation.json').unlink()
            r=publish(case,root)
            re=(np.sqrt(2)/3*8/r['RES'])**(4/3)*r['energy_in']**(-1/3)
            self.assertAlmostEqual(1/re,.001,places=12)
            (case/'published_ic.json').unlink()
            with self.assertRaises(FileExistsError):publish(case,root)

    def test_config_unsupported_fails_before_publication(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);case=self.setup_case(root)
            (root/'run.conf').write_text(CONFIG.replace('file="old.h5";', 'U="old.h5";'))
            with self.assertRaises(ValueError):publish(case,root)
            self.assertEqual(list((root/'initial-conditions').glob('*.h5')),[])
        with self.assertRaises(ValueError):patch_config(CONFIG.replace('NSS=512;', 'NSS=512; NSS=32;'),8,.02,1,'test')

if __name__=='__main__':unittest.main()
