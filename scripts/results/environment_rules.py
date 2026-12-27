"""Schema 1.2.0 environment rules shared by the result validators.

Checks that a recorded environment is internally consistent and agrees with the
rest of its document (docs/milestones/m4b1a-contract.md, sections 3 and 6). It
does not decide whether two environments are compatible; that is
scripts/experiments/compat.py.
"""

from __future__ import annotations

from typing import Any

NOT_APPLICABLE = "not_applicable"

STRICT_FIELDS = {
    "executable": ("status", "sha256"),
    "build": (
        "source_revision",
        "source_dirty",
        "llama_cpp_revision",
        "build_type",
        "compiler",
        "cuda_compiled",
        "cuda_toolkit_version",
        "cuda_architectures_requested",
        "ggml_system_info",
    ),
    "gpu": (
        "status",
        "cuda_device",
        "name",
        "memory_total_bytes",
        "compute_capability",
        "driver_version",
        "cuda_driver_version",
        "cuda_runtime_version",
    ),
    "host": ("architecture", "cpu_model", "logical_cpus", "usable_cpus"),
}
RECORDED_CHANGE_FIELDS = {
    "gpu": ("uuid", "pci_bus_id", "nvml_index"),
    "host": ("total_memory_bytes", "os_name", "os_distribution", "kernel_release"),
}
RESOLVED_EXECUTION_FIELDS = (
    "backend",
    "cuda_compiled",
    "offload",
    "offloaded_layers",
    "offloadable_layers",
    "gpu_device",
    "kv_cache_type",
    "kv_cache_offloaded",
    "flash_attention_resolved",
)


def strict_projection(environment: dict[str, Any]) -> dict[str, Any]:
    projection: dict[str, Any] = {
        "fingerprint_version": environment["fingerprint_version"]
    }
    for section, fields in STRICT_FIELDS.items():
        projection[section] = {field: environment[section][field] for field in fields}
    return projection


def recorded_changes(
    previous: dict[str, Any], current: dict[str, Any]
) -> list[dict[str, Any]]:
    changes = [
        {
            "field": f"environment.{section}.{field}",
            "recorded": previous[section][field],
            "current": current[section][field],
        }
        for section, fields in RECORDED_CHANGE_FIELDS.items()
        for field in fields
        if previous[section][field] != current[section][field]
    ]
    return sorted(changes, key=lambda change: change["field"])


def validate_environment(
    environment: dict[str, Any], doc: dict[str, Any], path: str, errors: list[str]
) -> None:
    """The environment must already satisfy the JSON Schema."""
    executable = environment["executable"]
    if executable["status"] == "available":
        if executable["sha256"] is None or executable["size_bytes"] is None:
            errors.append(f"{path}.executable: available without sha256 and size_bytes")
    elif executable["sha256"] is not None or not executable["detail"].strip():
        errors.append(
            f"{path}.executable: unavailable needs a null sha256 and a reason in detail"
        )

    build = environment["build"]
    for field, recorded in (
        ("source_revision", doc["quantleak"]["git_revision"]),
        ("source_dirty", doc["quantleak"]["git_dirty"]),
        ("compiler", doc["quantleak"]["compiler"]),
        ("build_type", doc["quantleak"]["build_type"]),
        ("llama_cpp_revision", doc["llama_cpp"]["revision"]),
    ):
        if build[field] != recorded:
            errors.append(
                f"{path}.build.{field}: {build[field]!r} does not match the document ({recorded!r})"
            )
    for field in ("cuda_toolkit_version", "cuda_architectures_requested"):
        if (build[field] == NOT_APPLICABLE) == build["cuda_compiled"]:
            errors.append(
                f"{path}.build.{field}: must be 'not_applicable' exactly in CPU-only builds"
            )

    gpu = environment["gpu"]
    backend = doc["configuration"]["execution"]["backend"]
    if backend == "cpu":
        for field, value in gpu.items():
            if value != NOT_APPLICABLE:
                errors.append(
                    f"{path}.gpu.{field}: must be 'not_applicable' for the CPU backend, got {value!r}"
                )
        return
    for field, value in gpu.items():
        if value == NOT_APPLICABLE:
            errors.append(f"{path}.gpu.{field}: must not be 'not_applicable' for the CUDA backend")
    if gpu["status"] == "available":
        if gpu["pci_bus_id"] is None or gpu["nvml_index"] is None:
            errors.append(f"{path}.gpu: available without pci_bus_id and nvml_index")
    elif not (gpu["detail"] or "").strip():
        errors.append(f"{path}.gpu.detail: unavailable needs a reason")


def validate_layer_counts(report: dict[str, Any], path: str, errors: list[str]) -> None:
    """Only a CPU execution can lack layer counts or a device by definition."""
    if report["backend"] == "cpu":
        return
    for field in ("offloaded_layers", "offloadable_layers", "gpu_device"):
        if report[field] == NOT_APPLICABLE:
            errors.append(f"{path}.{field}: 'not_applicable' is only valid for the CPU backend")


def validate_checkpoint_environment(doc: dict[str, Any], errors: list[str]) -> None:
    """checkpoint.identity.environment, environment_segments and resolved_execution."""
    path = "$.checkpoint"
    checkpoint = doc["checkpoint"]
    environment = doc["environment"]
    trials = doc["trials"]
    strict = strict_projection(environment)
    if checkpoint["identity"].get("environment") != strict:
        errors.append(
            f"{path}.identity.environment: is not the strict projection of $.environment"
        )

    segments = checkpoint.get("environment_segments")
    if not segments:
        errors.append(f"{path}.environment_segments: must have one entry per invocation")
    else:
        previous = None
        for index, segment in enumerate(segments):
            where = f"{path}.environment_segments[{index}]"
            first = segment["first_trial_index"]
            validate_environment(segment["environment"], doc, f"{where}.environment", errors)
            if strict_projection(segment["environment"]) != strict:
                errors.append(f"{where}.environment: strict fields differ from $.environment")
            if previous is None:
                if first != 0 or segment["changes"]:
                    errors.append(f"{where}: the first segment starts at trial 0 without changes")
            else:
                if not previous["first_trial_index"] < first <= len(trials):
                    errors.append(f"{where}.first_trial_index: {first} is out of order")
                if segment["changes"] != recorded_changes(
                    previous["environment"], segment["environment"]
                ):
                    errors.append(f"{where}.changes: do not match the previous segment")
            previous = segment
        if segments[-1]["environment"] != environment:
            errors.append(f"{path}.environment_segments: the last entry must equal $.environment")

    if "resolved_execution" not in checkpoint:
        errors.append(f"{path}.resolved_execution: required for schema 1.2.0")
        return
    resolved = checkpoint["resolved_execution"]
    reported = False
    for index, trial in enumerate(trials):
        engine = trial["engine"]
        if engine is None:
            if trial["status"] != "invalid":
                errors.append(f"$.trials[{index}]: a scored trial needs a resolved execution")
            continue
        execution = engine.get("execution")
        if execution is None:
            errors.append(f"$.trials[{index}].engine.execution: required for schema 1.2.0")
            continue
        reported = True
        validate_layer_counts(execution, f"$.trials[{index}].engine.execution", errors)
        for field in RESOLVED_EXECUTION_FIELDS:
            if resolved is None or resolved[field] != execution[field]:
                errors.append(
                    f"{path}.resolved_execution.{field}: does not match $.trials[{index}]"
                )
    if not reported and resolved is not None:
        errors.append(f"{path}.resolved_execution: must be null when no trial reports one")
