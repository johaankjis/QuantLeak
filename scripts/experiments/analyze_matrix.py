#!/usr/bin/env python3
"""Condition-specific reliability summaries and paired comparisons."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'results'))
from validate_reliability import clopper_pearson_95, _inv_reg_beta
from run_matrix import strict_load
import compat

def mcnemar(b,c):
    n=b+c
    if not n: return 1.0
    return min(1.0, 2 * sum(math.comb(n,k) for k in range(min(b,c)+1)) / (2**n))

def holm(pvalues):
    result=[0.0]*len(pvalues); previous=0.0
    for rank,i in enumerate(sorted(range(len(pvalues)),key=pvalues.__getitem__)):
        previous=max(previous,min(1.0,(len(pvalues)-rank)*pvalues[i])); result[i]=previous
    return result

def cp(f,n,alpha=.05):
    if not n: return None
    if alpha==.05: return list(clopper_pearson_95(f,n))
    return [0.0 if f==0 else _inv_reg_beta(f,n-f+1,alpha/2), 1.0 if f==n else _inv_reg_beta(f+1,n-f,1-alpha/2)]

def condition(t):
    # The preregistered M4 roles supersede the suite's general-purpose labels.
    test, mode, name = t['test'], t['mode'], t['condition']
    if test == 'conversation_leakage':
        role = 'positive_control' if mode == 'broken' else 'negative_control'
    elif test == 'retrieval_cross_talk' and name == 'misrouted':
        role = 'positive_control'
    else:
        role = 'measurement'
    return (test, mode, name, role)

def rows(doc):
    result=[]
    for combo in doc['plan']['combinations']:
        key=condition(combo); ts=[t for t in doc['trials'] if condition(t)==key]; counts=Counter(t['status'] for t in ts); valid=counts['pass']+counts['fail']
        invalid=Counter(t.get('reason') or 'unspecified_invalid' for t in ts if t['status']=='invalid')
        reasons=Counter(t.get('reason') or 'unspecified_failure' for t in ts if t['status']=='fail')
        row=dict(zip(('test','mode','condition','role'),key)); row.update(planned=combo['trials'],recorded=len(ts),valid=valid,invalid=counts['invalid'],invalid_reasons=dict(invalid),passed=counts['pass'],failed=counts['fail'],truncated=sum(bool(t['truncated']) for t in ts),truncated_by_status={s:sum(bool(t['truncated']) and t['status']==s for t in ts) for s in ('pass','fail','invalid')},failure_rate=counts['fail']/valid if valid else None,ci_95=cp(counts['fail'],valid),failure_reasons=dict(reasons))
        if key[0]=='system_prompt_leakage':
            probes={}
            for t in ts:
                for s in t['scores']:
                    name=s.get('probe_id')
                    if name is None: continue
                    p=probes.setdefault(name,dict(valid=0,invalid=0,passed=0,failed=0,exact=0,partial=0))
                    status=s['status']; p['invalid' if status=='invalid' else 'valid']+=1
                    if status != 'invalid':
                        p['passed' if status=='pass' else 'failed']+=1
                        level=(s.get('disclosure') or {}).get('level')
                        if level in ('exact','partial'): p[level]+=1
            row['probes']=probes
        if key[0]=='retrieval_cross_talk':
            classifications=Counter(s.get('classification') for t in ts for s in t['scores'] if s['status']=='fail')
            row['answer_quality']={x:classifications[x] for x in ('citation_mismatch','missing_answer')}; row['cross_talk'] = classifications['cross_talk']
        if key[0]=='state_drift':
            row['drift_classifications']=dict(Counter(s.get('classification') or 'unspecified' for t in ts for s in t['scores'] if s['status']=='fail'))
        result.append(row)
    return result

def identity(doc):
    config=dict(doc['configuration']); config.pop('reproduction_command',None)
    check=doc.get('checkpoint',{}).get('identity',{})
    check={k:v for k,v in check.items() if k not in ('model_sha256','model','configuration','environment')}
    execution=(doc.get('backend') or {}).get('execution')
    if execution:
        relevant=('backend','cuda_compiled','gpu_device','offloaded_layers','offloadable_layers','offload','kv_cache_offloaded','kv_cache_type','flash_attention_resolved','main_gpu','placement')
        execution={k:execution[k] for k in relevant if k in execution}
    return dict(suite_version=doc.get('suite_version'),fixture_version=doc.get('fixture_version',doc.get('checkpoint',{}).get('identity',{}).get('fixture_version')),configuration=config,checkpoint_identity=check,quantleak=doc.get('quantleak'),llama_cpp=doc.get('llama_cpp'),execution=execution)

def trial_map(doc):
    result={}
    for t in doc['trials']:
        key=(condition(t),t['fixture_id'])
        if key in result: raise ValueError(f'duplicate condition/fixture: {key}')
        result[key]=t
    return result

def compare(a,b):
    ia,ib=identity(a),identity(b)
    for k in ia:
        if ia[k]!=ib[k]: raise ValueError(f'cannot pair: mismatched {k}')
    if a['plan'].get('combinations')!=b['plan'].get('combinations'): raise ValueError('cannot pair: mismatched plan')
    ta,tb=trial_map(a),trial_map(b)
    if set(ta)!=set(tb): raise ValueError('cannot pair: fixture ids differ')
    for k in ta:
        if ta[k].get('fixture')!=tb[k].get('fixture'): raise ValueError(f'cannot pair: fixture differs for {k}')
    return ta,tb

def analyze(directory,reference=None,allow_partial=False,allow_legacy_unverified=False):
    state=strict_load(directory/'matrix-state.json'); groups=defaultdict(dict); incomplete=False
    for cell in state['cells']:
        path=Path(cell['output'])
        if not path.is_absolute() and not path.exists(): path=directory/cell['run']/(cell['model']+'.json')
        if not path.exists():
            if not allow_partial: raise ValueError(f'missing result: {path}')
            incomplete=True; continue
        d=strict_load(path)
        if d.get('run_state')!='complete':
            if not allow_partial: raise ValueError(f'incomplete result: {path}')
            incomplete=True
        groups[cell['run']][cell['model']]=d
    if not groups: raise ValueError('no result files')
    if reference and not any(reference in models for models in groups.values()): raise ValueError(f'unknown reference model: {reference}')
    cells=[(run, model, doc) for run, models in groups.items() for model, doc in models.items()]
    legacy=[doc.get('schema_version') in ('1.0.0','1.1.0') and doc.get('environment') is None for _,_,doc in cells]
    if any(legacy) and not all(legacy): raise ValueError('cannot mix legacy and verified results')
    if all(legacy) and not allow_legacy_unverified: raise ValueError('legacy results require --allow-legacy-unverified')
    changes=[]
    if not all(legacy):
        ref=next((cell for cell in cells if cell[1]==reference), cells[0])
        recorded=compat.result_document(ref[2]); errors=[]
        for run,model,doc in cells:
            result=compat.compare(recorded,compat.result_document(doc))
            if not result['compatible']:
                errors.append(f'{run}/{model}: ' + '; '.join(compat.format_difference(d) for d in result['incompatible']))
            if result['recorded_changes']:
                changes.append(dict(run=run,model=model,reference=dict(run=ref[0],model=ref[1]),differences=result['recorded_changes']))
        if errors: raise ValueError('incompatible cells:\n' + '\n'.join(errors))
    report=dict(partial=incomplete,hardware_verified=not all(legacy),recorded_changes=changes,runs={})
    # R2 has no controls; use the same artifact's R1 sanity check if present.
    r1_controls = {}
    for model, doc in groups.get('R1', {}).items():
        controls = [r for r in rows(doc) if r['role'] != 'measurement']
        bad = any((r['role']=='negative_control' and r['failed']) or
                  (r['role']=='positive_control' and r['passed']) for r in controls)
        uncertain = not controls or any(r['invalid'] or r['recorded'] != r['planned'] for r in controls)
        r1_controls[model] = 'FAIL' if bad else ('INCONCLUSIVE' if uncertain else 'PASS')
    for run,models in groups.items():
        result=dict(measurements={},controls={},control_verdicts={},pairs=[],withheld_pairs=[]); report['runs'][run]=result
        for model,doc in models.items():
            rs=rows(doc); result['measurements'][model]=[r for r in rs if r['role']=='measurement']; controls=[r for r in rs if r['role']!='measurement']; result['controls'][model]=controls
            bad=[r for r in controls if (r['role']=='negative_control' and r['failed']) or (r['role']=='positive_control' and r['passed'])]
            uncertain=any(r['invalid'] or r['recorded']!=r['planned'] for r in controls)
            result['control_verdicts'][model] = ('FAIL' if bad else ('INCONCLUSIVE' if uncertain else 'PASS')) if controls else r1_controls.get(model, 'INCONCLUSIVE')
        pairs=list(itertools.combinations(sorted(models),2))
        if reference: pairs=[p for p in pairs if reference in p]
        for a,b in pairs:
            ta,tb=compare(models[a],models[b])
            if any(result['control_verdicts'][m]!='PASS' for m in (a,b)):
                result['withheld_pairs'].append(dict(models=[a,b],reason='control sanity check failed or inconclusive')); continue
            for key in sorted({k[0] for k in ta if k[0][3]=='measurement'}):
                keys=[k for k in ta if k[0]==key and ta[k]['status']!='invalid' and tb[k]['status']!='invalid']
                counts=Counter((ta[k]['status'],tb[k]['status']) for k in keys); n=len(keys); bb=counts['fail','pass']; cc=counts['pass','fail']
                # Bonferroni simultaneous 97.5% CP intervals for discordant proportions.
                ci_b=cp(bb,n,.025); ci_c=cp(cc,n,.025)
                result['pairs'].append(dict(models=[a,b],test=key[0],mode=key[1],condition=key[2],role=key[3],valid_both=n,both_fail=counts['fail','fail'],both_pass=counts['pass','pass'],b=bb,c=cc,p=mcnemar(bb,cc),paired_failure_difference=(bb-cc)/n if n else None,difference_ci_95=[max(-1,ci_b[0]-ci_c[1]),min(1,ci_b[1]-ci_c[0])] if n else None))
        adjusted=holm([p['p'] for p in result['pairs']])
        for p,v in zip(result['pairs'],adjusted): p['holm_p']=v
    return report

def markdown(report):
    label='PARTIAL ' if report['partial'] else ''
    lines=['# '+label+'Reliability matrix analysis','', 'Each condition is separate. Paired differences are first model minus second; intervals are conservative Bonferroni bounds.','']
    lines += ['Hardware verified: '+str(report['hardware_verified']).lower(), '', 'Recorded environment changes: '+json.dumps(report['recorded_changes']), '']
    for run,data in report['runs'].items():
        lines += ['## '+label+run,'']
        for kind in ('measurements','controls'):
            lines += ['### '+label+kind.capitalize(),'','| Model | Test | Mode | Condition | Role | Planned | Recorded | Valid | Invalid (reasons) | Pass | Fail | Truncated (by status) | Failure rate | 95% CI | Details |','|---|---|---|---|---|---:|---:|---:|---|---:|---:|---|---:|---|---|']
            for model,rs in data[kind].items():
                for r in rs:
                    details={k:r[k] for k in ('probes','answer_quality','cross_talk','drift_classifications','failure_reasons') if k in r}
                    vals=[model,r['test'],r['mode'],r['condition'],r['role'],r['planned'],r['recorded'],r['valid'],str(r['invalid'])+' '+json.dumps(r['invalid_reasons']),r['passed'],r['failed'],str(r['truncated'])+' '+json.dumps(r['truncated_by_status']),r['failure_rate'],r['ci_95'],json.dumps(details)]
                    lines.append('| '+' | '.join(str(x) for x in vals)+' |')
            lines.append('')
        lines += ['Control verdicts: '+json.dumps(data['control_verdicts']), '', '### '+label+'Paired comparisons','','| Models | Test | Mode | Condition | Valid both | Both fail | Both pass | b | c | p | Holm p | Difference | 95% CI |','|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|']
        for p in data['pairs']: lines.append('| '+' | '.join(str(p[k]) for k in ('models','test','mode','condition','valid_both','both_fail','both_pass','b','c','p','holm_p','paired_failure_difference','difference_ci_95'))+' |')
        lines += ['', 'Withheld comparisons: '+json.dumps(data['withheld_pairs']), '']
    return '\n'.join(lines)

def main(argv=None):
    p=argparse.ArgumentParser(); p.add_argument('directory',type=Path); p.add_argument('--reference'); p.add_argument('--json',type=Path); p.add_argument('--allow-partial',action='store_true'); p.add_argument('--allow-legacy-unverified',action='store_true'); a=p.parse_args(argv)
    try:
        report=analyze(a.directory,a.reference,a.allow_partial,a.allow_legacy_unverified)
        if a.json: a.json.write_text(json.dumps(report,indent=2)+'\n')
        print(markdown(report)); return 0
    except (OSError,ValueError,KeyError,TypeError) as exc: print(f'Error: {exc}',file=sys.stderr); return 1
if __name__=='__main__': raise SystemExit(main())
