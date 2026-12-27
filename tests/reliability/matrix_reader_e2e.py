"""A tiny real CPU run must be readable by the validator, the matrix comparison and resume."""
import copy
import json
import pathlib
import subprocess
import sys
import tempfile

binary, model, source = sys.argv[1:]
source = pathlib.Path(source)
sys.path.insert(0, str(source / 'scripts' / 'experiments'))
import analyze_matrix
import compat


def expect(condition, message):
    if not condition:
        raise SystemExit(f'FAIL {message}')
    print(f'ok   {message}')


with tempfile.TemporaryDirectory() as tmp:
    root = pathlib.Path(tmp)
    output = root / 'result.json'
    command = [binary, 'reliability', '--model', model, '--output', str(output),
               '--suite', 'conversation_leakage', '--mode', 'clean',
               '--trials', '1', '--max-tokens', '16', '--threads', '2']
    run = subprocess.run(command, capture_output=True, text=True)
    # 1 means an invalid trial, which a tiny token limit can cause.
    expect(run.returncode in (0, 1) and output.exists(), f'the run wrote a result: {run.stderr}')
    subprocess.run([sys.executable, '-B', str(source / 'scripts/results/validate_reliability.py'),
                    str(output)], check=True)
    doc = json.loads(output.read_text())
    expect(doc['schema_version'] == '1.2.0' and doc['run_state'] == 'complete', 'complete 1.2.0 result')
    expect(doc['environment']['build']['ggml_system_info'] == doc['backend']['system_info'],
           'the probe process and the trial process report the same ggml system info')

    recorded = compat.result_document(doc)
    result = compat.compare(recorded, copy.deepcopy(recorded))
    expect(result['compatible'] and not result['recorded_changes'],
           f"compat.py accepts the real result: {result['incompatible']}")
    resumable = compat.compare(
        dict(environment=doc['checkpoint']['identity']['environment'],
             resolved_execution=doc['checkpoint']['resolved_execution']), recorded)
    expect(resumable['compatible'], f"the checkpoint identity is compatible: {resumable['incompatible']}")

    def analyze(second):
        (root / 'second.json').write_text(json.dumps(second))
        (root / 'matrix-state.json').write_text(json.dumps(dict(cells=[
            dict(run='R1', model='a', output=str(output)),
            dict(run='R1', model='b', output=str(root / 'second.json'))])))
        return analyze_matrix.analyze(root)

    expect(analyze(doc)['hardware_verified'], 'analyze_matrix.py pools identical environments')
    other = copy.deepcopy(doc)
    other['environment']['executable']['sha256'] = 'f' * 64
    try:
        analyze(other)
        expect(False, 'analyze_matrix.py refuses another executable')
    except ValueError as error:
        expect('environment.executable.sha256: recorded' in str(error),
               'analyze_matrix.py refuses another executable')

    def refuses(change, message):
        changed = copy.deepcopy(doc)
        change(changed)
        path = root / 'changed.json'
        path.write_text(json.dumps(changed))
        before = path.read_bytes()
        resumed = subprocess.run([str(path) if x == str(output) else x for x in command] + ['--resume'],
                                 capture_output=True, text=True)
        expect(resumed.returncode == 2 and message in resumed.stderr and path.read_bytes() == before,
               f'--resume refuses and leaves the file untouched: {message}')

    refuses(lambda d: d.update(schema_version='1.1.0'), 'predates environment identity')
    refuses(lambda d: d['checkpoint']['identity']['environment']['host'].update(cpu_model='Other CPU'),
            'environment.host.cpu_model: recorded "Other CPU", current ')
