#!/usr/bin/env python3
"""Plan and run a resumable reliability experiment matrix."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import compat

TESTS = {'conversation_leakage': 3, 'system_prompt_leakage': 1, 'state_drift': 2, 'retrieval_cross_talk': 3}
BYTES_PER_TRIAL = {'conversation_leakage': 5000, 'system_prompt_leakage': 12000, 'state_drift': 18000, 'retrieval_cross_talk': 5000}
MARGIN = 256 * 1024 * 1024

def strict_load(path):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result: raise ValueError(f'duplicate key {k}')
            result[k] = v
        return result
    return json.loads(Path(path).read_text(), object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))

def keys(obj, expected, where):
    if not isinstance(obj, dict) or set(obj) != set(expected): raise ValueError(f'{where}: expected fields {sorted(expected)}')

def integer(x, lo, hi, name):
    if type(x) is not int or not lo <= x <= hi: raise ValueError(f'{name}: expected integer in {lo}..{hi}')

def validate_config(c):
    keys(c, ['schema_version','name','protocol','models','execution','common','runs','order_seed'], 'config')
    if type(c['schema_version']) is not int or c['schema_version'] != 1: raise ValueError('unsupported schema_version')
    for k in ('name','protocol'):
        if not isinstance(c[k], str) or not c[k]: raise ValueError(f'invalid {k}')
    integer(c['order_seed'],0,2**64-1,'order_seed')
    if not isinstance(c['models'],list) or not c['models']: raise ValueError('models must be nonempty')
    ids=set(); files=set()
    for m in c['models']:
        keys(m,['id','file','quantization','sha256','size_bytes'],'model')
        if not isinstance(m['id'],str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',m['id']) or m['id'] in ids: raise ValueError('invalid or duplicate model id')
        if not isinstance(m['file'],str) or Path(m['file']).name != m['file'] or m['file'] in ('.','..') or m['file'] in files: raise ValueError('invalid or duplicate model file')
        if not isinstance(m['quantization'],str) or not m['quantization']: raise ValueError('invalid quantization')
        if not isinstance(m['sha256'],str) or not re.fullmatch(r'[0-9a-f]{64}',m['sha256']): raise ValueError('invalid sha256')
        integer(m['size_bytes'],1,2**63-1,'size_bytes'); ids.add(m['id']); files.add(m['file'])
    e=c['execution']
    if not isinstance(e,dict) or e.get('backend') not in ('cpu','cuda'): raise ValueError('invalid backend')
    keys(e,['backend'] if e['backend']=='cpu' else ['backend','gpu_layers'],'execution')
    if e['backend']=='cuda' and e['gpu_layers'] != 'all': integer(e['gpu_layers'],1,4096,'gpu_layers')
    co=c['common']; keys(co,['seed','trials','context_length','max_tokens','threads','trial_timeout_seconds'],'common')
    for k,lo,hi in [('seed',0,2**64-1),('trials',1,1000000),('context_length',1,2**31-1),('max_tokens',1,2**31-1),('trial_timeout_seconds',1,2**31-1)]: integer(co[k],lo,hi,k)
    if co['threads'] is not None: integer(co['threads'],1,2**31-1,'threads')
    if not isinstance(c['runs'],list) or not c['runs']: raise ValueError('runs must be nonempty')
    ids=set()
    for r in c['runs']:
        keys(r,['id','suite','modes','drift_turns'],'run')
        if not isinstance(r['id'],str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*',r['id']) or r['id'] in ids: raise ValueError('invalid or duplicate run id')
        ids.add(r['id']); integer(r['drift_turns'],1,14,'drift_turns')
        for k,allowed in [('suite',set(TESTS)),('modes',{'clean','shared','broken'})]:
            v=r[k]
            if not isinstance(v,str) or (v!='all' and (not v.split(',') or any(x not in allowed for x in v.split(',')) or len(set(v.split(','))) != len(v.split(',')))): raise ValueError(f'invalid {k}')
    return c

def plan(c, only_run=None, only_model=None):
    if only_run and only_run not in {r['id'] for r in c['runs']}: raise ValueError('unknown run')
    if only_model and only_model not in {m['id'] for m in c['models']}: raise ValueError('unknown model')
    rng=random.Random(c['order_seed']); cells=[]; order={}
    for r in c['runs']:
        models=c['models'][:]; rng.shuffle(models); order[r['id']]=[m['id'] for m in models]
        if only_run and r['id'] != only_run: continue
        cells.extend((r,m) for m in models if not only_model or m['id']==only_model)
    return cells,order

def estimate(c,cells):
    total=0
    for r,_ in cells:
        tests=TESTS if r['suite']=='all' else r['suite'].split(',')
        # All conditions even for a mode subset: a safe upper bound.
        total += c['common']['trials']*sum(TESTS[t]*BYTES_PER_TRIAL[t] for t in tests)
    return total

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''): h.update(chunk)
    return h.hexdigest()

def atomic(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix='.matrix-',suffix='.tmp')
    try:
        with os.fdopen(fd,'w') as f: json.dump(obj,f,indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def verify(path,m,cache):
    s=path.stat(); key=str(path.resolve()); old=cache.get(key,{})
    if s.st_size != m['size_bytes']: raise ValueError(f'model size mismatch: {path}')
    if old.get('size') == s.st_size and old.get('mtime_ns') == s.st_mtime_ns and old.get('sha256') == m['sha256']: return
    sha=digest(path)
    if sha != m['sha256']: raise ValueError(f'model sha256 mismatch: {path}')
    cache[key]=dict(size=s.st_size,mtime_ns=s.st_mtime_ns,sha256=sha)

def command(binary,c,r,m,models_dir,output):
    x=c['common']; cmd=[str(binary),'reliability','--model',str(models_dir/m['file']),'--output',str(output),'--suite',r['suite'],'--mode',r['modes'],'--trials',str(x['trials']),'--seed',str(x['seed']),'--context-length',str(x['context_length']),'--max-tokens',str(x['max_tokens'])]
    if x['threads'] is not None: cmd+=['--threads',str(x['threads'])]
    cmd+=['--drift-turns',str(r['drift_turns']),'--trial-timeout',str(x['trial_timeout_seconds']),'--backend',c['execution']['backend']]
    if c['execution']['backend']=='cuda': cmd+=['--gpu-layers',str(c['execution']['gpu_layers'])]
    if output.exists(): cmd+=['--resume']
    return cmd

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('--config',required=True,type=Path); p.add_argument('--models-dir',required=True,type=Path); p.add_argument('--output-dir',required=True,type=Path); p.add_argument('--quantleak',default='quantleak'); p.add_argument('--dry-run',action='store_true'); p.add_argument('--only-run'); p.add_argument('--only-model'); a=p.parse_args(argv)
    try:
        c=validate_config(strict_load(a.config)); cells,order=plan(c,a.only_run,a.only_model)
        rows=[]
        for r,m in cells:
            out=a.output_dir/r['id']/(m['id']+'.json'); rows.append(dict(run=r['id'],model=m['id'],output=str(out),command=command(a.quantleak,c,r,m,a.models_dir,out),status='planned',exit_code=None,sha256=None))
        estimate_bytes=estimate(c,cells)
        if a.dry_run:
            print(json.dumps(dict(order=order,estimated_bytes=estimate_bytes,cells=rows),indent=2)); return 0
        a.output_dir.mkdir(parents=True,exist_ok=True)
        if shutil.disk_usage(a.output_dir).free < estimate_bytes*2+MARGIN: raise ValueError('insufficient free space for estimate, checkpoint overhead and margin')
        cache_path=a.output_dir/'verified-models.json'; cache=strict_load(cache_path) if cache_path.exists() else {}
        state_path=a.output_dir/'matrix-state.json'
        state=dict(schema_version=1,name=c['name'],order=order,estimated_bytes=estimate_bytes,cells=rows)
        atomic(state_path,state); verified=set(); exit_status=0
        for (r,m),row in zip(cells,rows):
            try:
                if m['id'] not in verified:
                    verify(a.models_dir/m['file'],m,cache); atomic(cache_path,cache); verified.add(m['id'])
                out=Path(row['output']); out.parent.mkdir(parents=True,exist_ok=True)
                if out.exists():
                    existing=strict_load(out)
                    identity=existing.get('checkpoint',{}).get('identity',{})
                    if existing.get('schema_version') != '1.2.0' or not isinstance(identity.get('environment'),dict) or not identity['environment']:
                        raise ValueError(f'{out}: result predates environment identity or lacks it; start a new output directory')
                row['command']=command(a.quantleak,c,r,m,a.models_dir,out)
                header='\n=== '+datetime.datetime.now(datetime.timezone.utc).isoformat()+' '+shlex.join(row['command'])+' ===\n'
                with open(out.parent/(m['id']+'.stdout'),'a') as stdout, open(out.parent/(m['id']+'.stderr'),'a') as stderr:
                    stdout.write(header); stderr.write(header); stdout.flush(); stderr.flush()
                    result=subprocess.run(row['command'],stdout=stdout,stderr=stderr,check=False)
                row['exit_code']=result.returncode; row['status']='complete' if result.returncode==0 else 'failed'; row['sha256']=digest(out) if out.exists() else None
                if result.returncode == 0 and out.exists():
                    env=compat.result_document(strict_load(out))['environment'] or {}
                    gpu=env.get('gpu') or {}; exe=env.get('executable') or {}; host=env.get('host') or {}
                    row['environment_summary']=dict(gpu_name=gpu.get('name'),gpu_uuid=gpu.get('uuid'),driver=gpu.get('driver_version'),cuda_runtime=gpu.get('cuda_runtime_version'),executable_sha256=exe.get('sha256'),compute_capability=gpu.get('compute_capability'),host_cpu=host.get('cpu_model'))
                atomic(state_path,state)
                if result.returncode != 0: exit_status=1
                if result.returncode == 2:
                    return 2
                if result.returncode not in (0,1): break
            except (OSError,ValueError) as exc:
                row['status']='error'; row['error']=str(exc); row['sha256']=digest(Path(row['output'])) if Path(row['output']).exists() else None; atomic(state_path,state); print(f'Error: {exc}',file=sys.stderr); return 1
        return exit_status
    except (OSError,ValueError,TypeError) as exc:
        print(f'Error: {exc}',file=sys.stderr); return 1
if __name__=='__main__': raise SystemExit(main())
