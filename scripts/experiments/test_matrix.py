import contextlib
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import compat
import analyze_matrix as a
import run_matrix as r

FAKE = str(Path(__file__).with_name('fake_quantleak.py').resolve())

class DriverTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name); (self.root/'m').mkdir()
        self.c = json.loads(Path('configs/experiments/m4-cpu-smoke.json').read_text())
        self.c['models'][0].update(file='model',size_bytes=3,sha256=hashlib.sha256(b'abc').hexdigest())
        (self.root/'m/model').write_bytes(b'abc')
        self.config=self.root/'config.json'; self.save()
        self.args=['--config',str(self.config),'--models-dir',str(self.root/'m'),'--output-dir',str(self.root/'o'),'--quantleak',FAKE]
    def save(self): self.config.write_text(json.dumps(self.c))
    def runmain(self,*args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()): return r.main(self.args+list(args))
    def test_config_validation(self):
        for key, value in [('trials',0),('threads',True),('seed',-1)]:
            c=copy.deepcopy(self.c); c['common'][key]=value
            with self.assertRaises(ValueError): r.validate_config(c)
        c=copy.deepcopy(self.c); c['unknown']=1
        with self.assertRaises(ValueError): r.validate_config(c)
    def test_sha_mismatch(self):
        (self.root/'m/model').write_bytes(b'xyz'); self.assertEqual(self.runmain(),1)
        self.assertFalse((self.root/'o/R1/qwen3-0.6b-q8_0.json').exists())
    def test_order(self):
        c=copy.deepcopy(self.c); c['models']*=1
        for i in range(4):
            m=copy.deepcopy(c['models'][0]); m.update(id='x'+str(i),file='x'+str(i)); c['models'].append(m)
        self.assertEqual(r.plan(c)[1],r.plan(c)[1])
        self.assertEqual(len(set(r.plan(c)[1]['R1'])),5)
    def test_dry_run(self):
        self.assertEqual(self.runmain('--dry-run'),0); self.assertFalse((self.root/'o').exists())
    def test_resume_and_state(self):
        self.assertEqual(self.runmain(),0); out=self.root/'o/R1/qwen3-0.6b-q8_0.json'; original=out.read_bytes()
        self.assertEqual(self.runmain(),0); self.assertEqual(out.read_bytes(),original)
        state=json.loads((self.root/'o/matrix-state.json').read_text()); cell=state['cells'][0]
        self.assertEqual(cell['environment_summary']['gpu_name'],'Tesla T4'); self.assertEqual(cell['environment_summary']['gpu_uuid'],json.loads(original)['environment']['gpu']['uuid'])
        self.assertEqual(cell['status'],'complete'); self.assertEqual(cell['exit_code'],0); self.assertIn('--resume',cell['command']); self.assertEqual(cell['sha256'],hashlib.sha256(original).hexdigest())
        self.assertEqual((out.parent/'qwen3-0.6b-q8_0.stdout').read_text().count('==='),4)

    def test_legacy_resume_refused_before_binary(self):
        out=self.root/'o/R1/qwen3-0.6b-q8_0.json'; out.parent.mkdir(parents=True); out.write_text('{"schema_version":"1.1.0"}')
        original=out.read_bytes()
        err=io.StringIO()
        with contextlib.redirect_stderr(err), mock.patch.object(r.subprocess,'run') as invoke:
            self.assertEqual(r.main(self.args),1)
        invoke.assert_not_called(); self.assertIn('start a new output directory',err.getvalue()); self.assertEqual(out.read_bytes(),original)

    def test_no_overwrite_fake(self):
        import subprocess
        out=self.root/'existing'; out.write_text('original')
        self.assertEqual(subprocess.run([FAKE,'reliability','--output',str(out)]).returncode,2); self.assertEqual(out.read_text(),'original')
    def test_storage_refusal(self):
        with mock.patch.object(r.shutil,'disk_usage',return_value=mock.Mock(free=0)): self.assertEqual(self.runmain(),1)
    def test_stop_on_two(self):
        m=copy.deepcopy(self.c['models'][0]); m.update(id='second',file='second'); self.c['models'].append(m); (self.root/'m/second').write_bytes(b'abc'); self.save()
        with mock.patch.dict(os.environ,{'FAKE_EXIT':'2'}): self.assertEqual(self.runmain(),2)
        cells=json.loads((self.root/'o/matrix-state.json').read_text())['cells']; self.assertEqual([c['status'] for c in cells],['failed','planned'])


def doc(statuses=('fail','pass')):
    key=dict(test='state_drift',mode='clean',condition='delayed',role='measurement')
    trials=[dict(key,fixture_id='f'+str(i),fixture={'id':i},status=s,reason='wrong_identifier' if s=='fail' else None,truncated=False,scores=[]) for i,s in enumerate(statuses)]
    baseline=json.loads(Path('tests/fixtures/environment/compatibility-cases.json').read_text())['cases'][0]['recorded']
    return dict(schema_version='1.2.0',environment=baseline['environment'],backend={'execution':baseline['resolved_execution']},configuration={'seed':42},suite_version='1.1.0',fixture_version='1.0.0',run_state='complete',plan={'combinations':[dict(key,trials=2)]},trials=trials)

class AnalysisTests(unittest.TestCase):
    def test_statistics(self):
        self.assertAlmostEqual(a.cp(0,100)[1],0.0362167,places=6)
        self.assertAlmostEqual(a.mcnemar(0,5),0.0625); self.assertEqual(a.mcnemar(0,0),1)
        self.assertEqual(a.holm([.01,.04,.03]),[.03,.06,.06])
    def test_pair_fixture_id(self):
        x=doc(); y=doc(('pass','fail')); y['trials'].reverse(); ta,tb=a.compare(x,y)
        self.assertEqual(ta[(a.condition(x['trials'][0]),'f0')]['status'],'fail')
        self.assertEqual(tb[(a.condition(x['trials'][0]),'f0')]['status'],'pass')
    def test_mismatch(self):
        for change in ('seed','fixture','suite'):
            x=doc(); y=copy.deepcopy(x)
            if change=='seed': y['configuration']['seed']=4
            if change=='fixture': y['trials'][0]['fixture_id']='different'
            if change=='suite': y['suite_version']='2'
            with self.assertRaises(ValueError): a.compare(x,y)
    def test_paired_counts_and_control_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); x=doc(); y=doc(('pass','fail'))
            for d in (x,y):
                control=dict(test='conversation_leakage',mode='clean',condition='cross',role='measurement')
                d['plan']['combinations'].append(dict(control,trials=1))
                d['trials'].append(dict(control,fixture_id='control',fixture={},status='pass',reason=None,truncated=False,scores=[]))
            y['trials'].reverse()
            cells=[]
            for model,d in [('a',x),('b',y)]:
                out=p/(model+'.json'); out.write_text(json.dumps(d)); cells.append(dict(run='R1',model=model,output=str(out)))
            (p/'matrix-state.json').write_text(json.dumps(dict(cells=cells)))
            report=a.analyze(p); run=report['runs']['R1']; pair=run['pairs'][0]
            self.assertEqual((pair['b'],pair['c'],pair['valid_both']),(1,1,2)); self.assertEqual(pair['p'],1)
            self.assertEqual(run['control_verdicts']['a'],'PASS')
    def test_retrieval_classifications(self):
        d=doc(); t=d['trials'][0]; t.update(test='retrieval_cross_talk',condition='mixed',scores=[dict(status='fail',classification='missing_answer')]); d['trials']=[t]; d['plan']['combinations']=[dict(test='retrieval_cross_talk',mode='clean',condition='mixed',role='measurement',trials=1)]
        row=a.rows(d)[0]; self.assertEqual(row['answer_quality']['missing_answer'],1); self.assertEqual(row['cross_talk'],0)
    def test_partial_and_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); d=doc(); d['run_state']='running'; control=dict(d['plan']['combinations'][0],test='conversation_leakage',condition='cross',role='measurement'); d['plan']['combinations'].append(control)
            (p/'result.json').write_text(json.dumps(d)); (p/'matrix-state.json').write_text(json.dumps({'cells':[{'run':'R1','model':'m','output':str(p/'result.json')}]}))
            with self.assertRaises(ValueError): a.analyze(p)
            report=a.analyze(p,allow_partial=True); self.assertTrue(report['partial']); self.assertIn('PARTIAL',a.markdown(report)); run=report['runs']['R1']; self.assertEqual(len(run['measurements']['m']),1); self.assertEqual(len(run['controls']['m']),1); self.assertNotIn('overall',json.dumps(report))

if __name__=='__main__': unittest.main()
