import copy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import analyze_matrix
import compat
from test_matrix import doc

FIXTURE = Path('tests/fixtures/environment/compatibility-cases.json')

class ParityTests(unittest.TestCase):
    def test_all_cases(self):
        cases=json.loads(FIXTURE.read_text())['cases']
        self.assertEqual(len(cases),23)
        for case in cases:
            with self.subTest(case=case['name']):
                result=compat.compare(case['recorded'],case['current'])
                self.assertEqual(result['compatible'],case['expected']['compatible'])
                self.assertEqual([{k:d[k] for k in ('field','kind')} for d in result['incompatible']],case['expected']['incompatible'])
                self.assertEqual([d['field'] for d in result['recorded_changes']],case['expected']['recorded_changes'])

class MatrixCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.root=Path(self.tmp.name)
    def write(self, docs):
        cells=[]
        for model, d in docs.items():
            path=self.root/(model+'.json'); path.write_text(json.dumps(d)); cells.append(dict(run='R1',model=model,output=str(path)))
        (self.root/'matrix-state.json').write_text(json.dumps(dict(cells=cells)))
    def test_compatible_and_uuid_change(self):
        x=doc(); y=copy.deepcopy(x); self.write({'a':x,'b':y})
        self.assertTrue(analyze_matrix.analyze(self.root)['hardware_verified'])
        y['environment']['gpu']['uuid']='GPU-other'; self.write({'a':x,'b':y})
        report=analyze_matrix.analyze(self.root)
        self.assertEqual(report['recorded_changes'][0]['differences'][0]['field'],'environment.gpu.uuid')
        self.assertIn('GPU-other',analyze_matrix.markdown(report))
    def test_strict_differences_and_diagnostics(self):
        changes=[('environment','gpu','name','NVIDIA L4'),('environment','gpu','driver_version','new'),('environment','gpu','cuda_runtime_version','new'),('environment','executable','sha256','new'),('backend','execution','offload','partial'),('environment','gpu','name',None)]
        for section,sub,key,value in changes:
            with self.subTest(field=key,value=value):
                x=doc(); y=copy.deepcopy(x); y[section][sub][key]=value; self.write({'a':x,'b':y})
                with self.assertRaises(ValueError) as error: analyze_matrix.analyze(self.root)
                self.assertIn('R1/b',str(error.exception)); self.assertIn(key,str(error.exception)); self.assertIn('recorded ',str(error.exception)); self.assertIn('current ',str(error.exception))
                if key=='name' and value=='NVIDIA L4': self.assertIn('recorded "Tesla T4", current "NVIDIA L4"',str(error.exception))
    def test_missing_whole_environment_and_execution(self):
        for key in ('environment','backend'):
            x=doc(); x.pop(key); self.write({'a':x})
            with self.assertRaises(ValueError) as error: analyze_matrix.analyze(self.root)
            self.assertIn('missing',str(error.exception))
    def test_legacy_policy_and_preservation(self):
        cells=[]; snapshots={}
        for version in ('1.0.0','1.1.0'):
            source=Path('scripts/experiments/fixtures')/('legacy-'+version+'.json'); target=self.root/(version+'.json')
            shutil.copy2(source,target); snapshots[target]=(target.read_bytes(),target.stat().st_mtime_ns)
            cells.append(dict(run='R1',model=version,output=str(target)))
        (self.root/'matrix-state.json').write_text(json.dumps(dict(cells=cells)))
        with self.assertRaisesRegex(ValueError,'allow-legacy-unverified'): analyze_matrix.analyze(self.root)
        report=analyze_matrix.analyze(self.root,allow_legacy_unverified=True)
        self.assertFalse(report['hardware_verified']); self.assertIn('Hardware verified: false',analyze_matrix.markdown(report))
        for path, snapshot in snapshots.items(): self.assertEqual((path.read_bytes(),path.stat().st_mtime_ns),snapshot)
        self.write({'legacy':json.loads(next(iter(snapshots)).read_text()),'verified':doc()})
        with self.assertRaisesRegex(ValueError,'mix legacy'): analyze_matrix.analyze(self.root,allow_legacy_unverified=True)
