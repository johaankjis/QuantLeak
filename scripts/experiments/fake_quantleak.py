#!/usr/bin/env python3
"""Small subprocess double with reliability output refusal/resume semantics."""
import json
import os
from pathlib import Path
import sys
args = sys.argv[1:]
out = Path(args[args.index('--output') + 1])
if out.exists() and '--resume' not in args:
    sys.exit(2)
if not out.exists():
    fixture = Path(__file__).resolve().parents[2] / 'tests/fixtures/environment/compatibility-cases.json'
    baseline = json.loads(fixture.read_text())['cases'][0]['recorded']
    environment = json.loads(os.environ['FAKE_ENVIRONMENT']) if 'FAKE_ENVIRONMENT' in os.environ else baseline['environment']
    out.write_text(json.dumps({'fake': True, 'schema_version': '1.2.0', 'environment': environment,
                               'backend': {'execution': baseline['resolved_execution']},
                               'checkpoint': {'identity': {'environment': environment}}}))
sys.exit(int(os.environ.get('FAKE_EXIT', '0')))
