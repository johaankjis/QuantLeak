"""Amendment A1 environment and resolved-execution comparison."""
import json

STRICT = {
    'environment': ('fingerprint_version',),
    'environment.executable': ('status', 'sha256'),
    'environment.build': ('source_revision', 'source_dirty', 'llama_cpp_revision', 'build_type', 'compiler', 'cuda_compiled', 'cuda_toolkit_version', 'cuda_architectures_requested', 'ggml_system_info'),
    'environment.gpu': ('status', 'cuda_device', 'name', 'memory_total_bytes', 'compute_capability', 'driver_version', 'cuda_driver_version', 'cuda_runtime_version'),
    'environment.host': ('architecture', 'cpu_model', 'logical_cpus', 'usable_cpus'),
    'resolved_execution': ('backend', 'cuda_compiled', 'offload', 'offloaded_layers', 'offloadable_layers', 'gpu_device', 'kv_cache_type', 'kv_cache_offloaded', 'flash_attention_resolved'),
}
RECORDED = {
    'environment.gpu': ('uuid', 'pci_bus_id', 'nvml_index'),
    'environment.host': ('total_memory_bytes', 'os_name', 'os_distribution', 'kernel_release'),
}

def _get(obj, path):
    for part in path.split('.'):
        if not isinstance(obj, dict): return None
        obj = obj.get(part)
    return obj

def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)

def _equal(left, right):
    """JSON equality (Amendment A2): numbers by value, booleans never equal numbers."""
    if _is_number(left) and _is_number(right): return left == right
    if isinstance(left, bool) or isinstance(right, bool): return type(left) is type(right) and left == right
    if type(left) is not type(right): return False
    if isinstance(left, dict): return left.keys() == right.keys() and all(_equal(left[k], right[k]) for k in left)
    if isinstance(left, list): return len(left) == len(right) and all(_equal(a, b) for a, b in zip(left, right))
    return left == right

def _status_ok(status, document):
    """gpu.status rule (A1/A2): a CUDA-backend side requires available."""
    if _get(document, 'resolved_execution.backend') == 'cuda': return status == 'available'
    return status in ('available', 'not_applicable')

def compare(recorded, current):
    """Return sorted incompatibilities and recorded changes with both values."""
    incompatible, changes = [], []
    missing_sections = set()
    for section, fields in STRICT.items():
        if any(section.startswith(parent + '.') for parent in missing_sections): continue
        left, right = _get(recorded, section), _get(current, section)
        if not isinstance(left, dict) or not isinstance(right, dict):
            incompatible.append(dict(field=section, kind='missing', recorded=left, current=right))
            missing_sections.add(section)
            continue
        for field in fields:
            path = section + '.' + field
            old, new = left.get(field), right.get(field)
            if old is None or new is None: kind = 'missing'
            elif path == 'environment.executable.status' and (old != 'available' or new != 'available'): kind = 'unavailable'
            elif path == 'environment.gpu.status' and (not _status_ok(old, recorded) or not _status_ok(new, current)): kind = 'unavailable'
            elif not _equal(old, new): kind = 'different'
            else: continue
            incompatible.append(dict(field=path, kind=kind, recorded=old, current=new))
    for section, fields in RECORDED.items():
        if any(section == parent or section.startswith(parent + '.') for parent in missing_sections): continue
        left, right = _get(recorded, section), _get(current, section)
        for field in fields:
            old, new = left.get(field), right.get(field)
            if not _equal(old, new):
                changes.append(dict(field=section+'.'+field, recorded=old, current=new))
    incompatible.sort(key=lambda x: x['field']); changes.sort(key=lambda x: x['field'])
    return dict(compatible=not incompatible, incompatible=incompatible, recorded_changes=changes)

def format_difference(difference):
    return '{}: recorded {}, current {}{}'.format(difference['field'], json.dumps(difference['recorded'], ensure_ascii=False), json.dumps(difference['current'], ensure_ascii=False), ' ('+difference['kind']+')' if 'kind' in difference else '')

def result_document(doc):
    return dict(environment=doc.get('environment'), resolved_execution=(doc.get('backend') or {}).get('execution'))
