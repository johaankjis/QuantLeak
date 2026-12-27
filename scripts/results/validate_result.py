#!/usr/bin/env python3
"""Validate a QuantLeak benchmark result JSON document against the v1 contract.

Uses only the Python standard library. First interprets the exact subset of
JSON Schema draft 2020-12 keywords used in schemas/benchmark-result-v1.schema.json
(failing on any unsupported keyword), then checks contract semantics
independently of the C++ implementation.
"""

from __future__ import annotations

import argparse
import base64
import binascii
from datetime import datetime
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import environment_rules

DRAFT_2020_12_URI = "https://json-schema.org/draft/2020-12/schema"

SUPPORTED_SCHEMA_KEYWORDS = frozenset(
    {
        "$schema",
        "$id",
        "title",
        "description",
        "$defs",
        "$ref",
        "type",
        "required",
        "properties",
        "additionalProperties",
        "items",
        "enum",
        "pattern",
        "minLength",
        "minimum",
        "maximum",
        "oneOf",
    }
)

VALID_JSON_TYPES = frozenset(
    {"object", "array", "string", "integer", "number", "boolean", "null"}
)

METRIC_NAMES = (
    "model_load_ms",
    "tokenization_ms",
    "context_setup_ms",
    "prompt_evaluation_ms",
    "prompt_tokens_per_second",
    "time_to_first_token_ms",
    "generation_ms",
    "generation_tokens_per_second",
    "total_ms",
    "prompt_tokens",
    "generated_tokens",
    "peak_rss_bytes",
    "peak_vram_bytes",
)

FLOAT_REL_TOL = 1e-9
FLOAT_ABS_TOL = 1e-9


class SchemaError(Exception):
    """Raised when the JSON Schema file itself is invalid or uses an unknown keyword."""


def find_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_schema_path() -> Path:
    return find_repo_root() / "schemas" / "benchmark-result-v1.schema.json"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant is not allowed: {token}")


def load_json_strict(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_constant=_reject_json_constant)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _json_equal(left: Any, right: Any) -> bool:
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if type(left) is type(right):
        if isinstance(left, list):
            return len(left) == len(right) and all(
                _json_equal(a, b) for a, b in zip(left, right)
            )
        if isinstance(left, dict):
            return left.keys() == right.keys() and all(
                _json_equal(left[k], right[k]) for k in left
            )
        return left == right
    if _is_number(left) and _is_number(right):
        return left == right
    return False


def _matches_type(value: Any, type_name: str) -> bool:
    if type_name == "null":
        return value is None
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "integer":
        return _is_int(value)
    if type_name == "number":
        return _is_number(value)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "object":
        return isinstance(value, dict)
    return False


def _compile_ecma_pattern(pattern: str) -> re.Pattern[str]:
    # In Python regex, "$" matches before a trailing newline; ECMA-262 "$" does not.
    if pattern.endswith("$") and not pattern.endswith(r"\$"):
        pattern = pattern[:-1] + r"\Z"
    return re.compile(pattern)


def _resolve_ref(ref: str, root_schema: dict[str, Any]) -> dict[str, Any]:
    prefix = "#/$defs/"
    if not isinstance(ref, str) or not ref.startswith(prefix):
        raise SchemaError(f"Unsupported $ref target: {ref!r}")
    name = ref[len(prefix) :]
    defs = root_schema.get("$defs")
    if not isinstance(defs, dict) or name not in defs or not isinstance(defs[name], dict):
        raise SchemaError(f"Unresolved $ref target: {ref!r}")
    return defs[name]


def check_schema_supported(
    schema: Any, root_schema: dict[str, Any] | None = None, path: str = "$"
) -> None:
    """Verify the schema uses only the exact keywords implemented by this validator."""
    if not isinstance(schema, dict):
        raise SchemaError(f"{path}: schema node must be an object")

    if root_schema is None:
        root_schema = schema
        if schema.get("$schema") != DRAFT_2020_12_URI:
            raise SchemaError(
                f"{path}.$schema: expected {DRAFT_2020_12_URI!r}, got {schema.get('$schema')!r}"
            )

    unknown = sorted(set(schema.keys()) - SUPPORTED_SCHEMA_KEYWORDS)
    if unknown:
        raise SchemaError(f"{path}: unsupported schema keyword(s): {', '.join(unknown)}")

    if "$defs" in schema:
        defs = schema["$defs"]
        if not isinstance(defs, dict):
            raise SchemaError(f"{path}.$defs: must be an object")
        for def_name, def_schema in defs.items():
            check_schema_supported(def_schema, root_schema, f"{path}.$defs.{def_name}")

    if "$ref" in schema:
        _resolve_ref(schema["$ref"], root_schema)

    if "type" in schema:
        t = schema["type"]
        if isinstance(t, str):
            if t not in VALID_JSON_TYPES:
                raise SchemaError(f"{path}.type: unknown type {t!r}")
        elif isinstance(t, list) and t and all(
            isinstance(item, str) and item in VALID_JSON_TYPES for item in t
        ):
            pass
        else:
            raise SchemaError(f"{path}.type: invalid type specification {t!r}")

    if "required" in schema:
        req = schema["required"]
        if not isinstance(req, list) or not all(isinstance(k, str) for k in req):
            raise SchemaError(f"{path}.required: must be an array of strings")

    if "properties" in schema:
        props = schema["properties"]
        if not isinstance(props, dict):
            raise SchemaError(f"{path}.properties: must be an object")
        for prop_name, prop_schema in props.items():
            check_schema_supported(prop_schema, root_schema, f"{path}.properties.{prop_name}")

    if "additionalProperties" in schema:
        ap = schema["additionalProperties"]
        if isinstance(ap, bool):
            pass
        elif isinstance(ap, dict):
            check_schema_supported(ap, root_schema, f"{path}.additionalProperties")
        else:
            raise SchemaError(f"{path}.additionalProperties: must be boolean or schema object")

    if "items" in schema:
        check_schema_supported(schema["items"], root_schema, f"{path}.items")

    if "enum" in schema:
        if not isinstance(schema["enum"], list) or not schema["enum"]:
            raise SchemaError(f"{path}.enum: must be a non-empty array")

    if "pattern" in schema:
        if not isinstance(schema["pattern"], str):
            raise SchemaError(f"{path}.pattern: must be a string")
        try:
            _compile_ecma_pattern(schema["pattern"])
        except re.error as exc:
            raise SchemaError(f"{path}.pattern: invalid regex: {exc}") from exc

    if "minLength" in schema:
        if not _is_int(schema["minLength"]) or schema["minLength"] < 0:
            raise SchemaError(f"{path}.minLength: must be a non-negative integer")

    for bound in ("minimum", "maximum"):
        if bound in schema and not _is_number(schema[bound]):
            raise SchemaError(f"{path}.{bound}: must be a finite number")

    if "oneOf" in schema:
        branches = schema["oneOf"]
        if not isinstance(branches, list) or not branches:
            raise SchemaError(f"{path}.oneOf: must be a non-empty array")
        for idx, branch in enumerate(branches):
            check_schema_supported(branch, root_schema, f"{path}.oneOf[{idx}]")


def validate_against_schema(
    instance: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any] | None = None,
    path: str = "$",
    active_refs: frozenset[str] = frozenset(),
) -> list[str]:
    if root_schema is None:
        check_schema_supported(schema)
        root_schema = schema

    errors: list[str] = []

    if "$ref" in schema:
        ref = schema["$ref"]
        if ref in active_refs:
            raise SchemaError(f"{path}: circular $ref detected: {ref}")
        target = _resolve_ref(ref, root_schema)
        errors.extend(
            validate_against_schema(
                instance, target, root_schema, path, active_refs | {ref}
            )
        )

    if "type" in schema:
        expected = schema["type"]
        allowed = [expected] if isinstance(expected, str) else expected
        if not any(_matches_type(instance, t) for t in allowed):
            errors.append(
                f"{path}: expected type {' or '.join(allowed)}, got {type(instance).__name__}"
            )
            return errors

    if "enum" in schema:
        if not any(_json_equal(instance, candidate) for candidate in schema["enum"]):
            errors.append(f"{path}: value {instance!r} is not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(
                f"{path}: string length {len(instance)} is below minLength {schema['minLength']}"
            )
        if "pattern" in schema:
            compiled = _compile_ecma_pattern(schema["pattern"])
            if compiled.search(instance) is None:
                errors.append(
                    f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}"
                )

    if _is_number(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} is below minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} exceeds maximum {schema['maximum']}")

    if isinstance(instance, dict):
        if "required" in schema:
            for key in schema["required"]:
                if key not in instance:
                    errors.append(f"{path}: missing required property {key!r}")

        props = schema.get("properties", {})
        for key, prop_schema in props.items():
            if key in instance:
                errors.extend(
                    validate_against_schema(
                        instance[key], prop_schema, root_schema, f"{path}.{key}", active_refs
                    )
                )

        if "additionalProperties" in schema:
            ap = schema["additionalProperties"]
            extra_keys = [k for k in instance if k not in props]
            if ap is False:
                for key in extra_keys:
                    errors.append(f"{path}: additional property {key!r} is not allowed")
            elif isinstance(ap, dict):
                for key in extra_keys:
                    errors.extend(
                        validate_against_schema(
                            instance[key], ap, root_schema, f"{path}.{key}", active_refs
                        )
                    )

    if isinstance(instance, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(instance):
            errors.extend(
                validate_against_schema(
                    item, item_schema, root_schema, f"{path}[{idx}]", active_refs
                )
            )

    if "oneOf" in schema:
        matches = 0
        branch_errors: list[list[str]] = []
        for branch in schema["oneOf"]:
            sub_errors = validate_against_schema(
                instance, branch, root_schema, path, active_refs
            )
            if not sub_errors:
                matches += 1
            else:
                branch_errors.append(sub_errors)
        if matches == 0:
            detail = "; ".join(f"option {i}: {errs[0]}" for i, errs in enumerate(branch_errors))
            errors.append(f"{path}: did not match any oneOf branch ({detail})")
        elif matches > 1:
            errors.append(f"{path}: matched {matches} oneOf branches (expected exactly 1)")

    return errors


def _parse_utc_timestamp(value: str, path: str, errors: list[str]) -> datetime | None:
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        errors.append(f"{path}: invalid UTC timestamp {value!r}: {exc}")
        return None


def _close(actual: float, expected: float) -> bool:
    return math.isclose(actual, expected, rel_tol=FLOAT_REL_TOL, abs_tol=FLOAT_ABS_TOL)


def _parse_schema_version(version: str) -> tuple[int, int, int]:
    parts = version.split(".")
    return int(parts[0]), int(parts[1]), int(parts[2])


def _validate_execution_options(
    options: dict[str, Any], path: str, errors: list[str]
) -> None:
    backend = options["backend"]
    gpu_layers = options["gpu_layers"]
    main_gpu = options["main_gpu"]
    if backend == "cpu":
        if gpu_layers is not None:
            errors.append(f"{path}.gpu_layers: must be null when backend is 'cpu'")
        if main_gpu != 0:
            errors.append(f"{path}.main_gpu: must be 0 when backend is 'cpu'")
    elif backend == "cuda":
        if gpu_layers is None:
            errors.append(
                f"{path}.gpu_layers: must be 'all' or an integer in 1..4096 when backend is 'cuda'"
            )


def _validate_execution_report(
    report: dict[str, Any],
    expected_requested: dict[str, Any] | None,
    path: str,
    errors: list[str],
) -> None:
    _validate_execution_options(report["requested"], f"{path}.requested", errors)
    if expected_requested is not None and not _json_equal(
        report["requested"], expected_requested
    ):
        errors.append(
            f"{path}.requested: does not match configuration.execution"
        )

    environment_rules.validate_layer_counts(report, path, errors)
    offloaded, offloadable = (
        None if report[field] == environment_rules.NOT_APPLICABLE else report[field]
        for field in ("offloaded_layers", "offloadable_layers")
    )
    if offloaded is not None and offloadable is not None:
        if offloaded == 0:
            expected_offload = "none"
        elif offloaded < offloadable:
            expected_offload = "partial"
        else:
            expected_offload = "full"
        if report["offload"] != expected_offload:
            errors.append(
                f"{path}.offload: expected {expected_offload!r} for {offloaded}/{offloadable} layers, got {report['offload']!r}"
            )

    requested_backend = (
        expected_requested["backend"]
        if expected_requested is not None
        else report["requested"]["backend"]
    )
    if requested_backend == "cuda" or report["backend"] == "cuda":
        if report["backend"] != "cuda":
            errors.append(
                f"{path}.backend: expected 'cuda' when CUDA execution was requested, got {report['backend']!r}"
            )
        if not report["cuda_compiled"]:
            errors.append(
                f"{path}.cuda_compiled: must be true when backend is 'cuda'"
            )
        if not report["offload_evidence"].strip():
            errors.append(
                f"{path}.offload_evidence: must be non-empty when backend is 'cuda'"
            )
        if offloaded is None or offloaded < 1:
            errors.append(
                f"{path}.offloaded_layers: must be >= 1 when backend is 'cuda'"
            )
        if report["offload"] not in ("partial", "full"):
            errors.append(
                f"{path}.offload: must be 'partial' or 'full' when backend is 'cuda', got {report['offload']!r}"
            )
    elif requested_backend == "cpu":
        if report["backend"] != "cpu":
            errors.append(
                f"{path}.backend: expected 'cpu' when CPU execution was requested, got {report['backend']!r}"
            )
        if report["kv_cache_offloaded"]:
            errors.append(
                f"{path}.kv_cache_offloaded: must be false when backend is 'cpu'"
            )
        if report["offload"] != "none":
            errors.append(
                f"{path}.offload: expected 'none' when backend is 'cpu', got {report['offload']!r}"
            )


def _validate_gpu_memory(
    gpu: dict[str, Any],
    peak_vram_bytes: int | None,
    effective_backend: str | None,
    path: str,
    errors: list[str],
) -> None:
    if gpu["peak_is_sampled"] is not True:
        errors.append(f"{path}.peak_is_sampled: must be true")

    process_peak = gpu["process_peak_sampled_bytes"]
    if not _json_equal(peak_vram_bytes, process_peak):
        errors.append(
            f"{path}.process_peak_sampled_bytes: {process_peak!r} does not equal metrics.peak_vram_bytes ({peak_vram_bytes!r})"
        )

    if gpu["process_attribution"] != "available" and process_peak is not None:
        errors.append(
            f"{path}.process_peak_sampled_bytes: must be null when process_attribution is {gpu['process_attribution']!r}"
        )

    if effective_backend == "cpu":
        if gpu["status"] != "unsupported":
            errors.append(
                f"{path}.status: must be 'unsupported' for CPU backend, got {gpu['status']!r}"
            )
        if process_peak is not None:
            errors.append(
                f"{path}.process_peak_sampled_bytes: must be null for CPU backend"
            )

    total = gpu["device_total_bytes"]
    if total is not None:
        free_before = gpu["device_free_before_load_bytes"]
        used_before = gpu["device_used_before_load_bytes"]
        if free_before is not None and free_before > total:
            errors.append(
                f"{path}.device_free_before_load_bytes: {free_before} exceeds device_total_bytes ({total})"
            )
        if used_before is not None and used_before > total:
            errors.append(
                f"{path}.device_used_before_load_bytes: {used_before} exceeds device_total_bytes ({total})"
            )

    if (
        gpu["other_processes_before_load"] == 0
        and gpu["other_processes_used_before_load_bytes"] not in (None, 0)
    ):
        errors.append(
            f"{path}.other_processes_used_before_load_bytes: must be 0 or null when other_processes_before_load is 0"
        )


def _validate_trial_semantics(
    trial: dict[str, Any],
    path: str,
    expected_index: int,
    max_tokens: int,
    backend_name: str | None,
    config_execution: dict[str, Any] | None,
    require_v1_1: bool,
    errors: list[str],
) -> None:
    if trial["index"] != expected_index:
        errors.append(
            f"{path}.index: expected sequential index {expected_index}, got {trial['index']}"
        )

    status = trial["status"]
    if status == "failed":
        if trial["metrics"] is not None or trial["memory"] is not None or trial["output"] is not None:
            errors.append(f"{path}: failed trial must have null metrics, memory, and output")
        if require_v1_1:
            if "execution" not in trial:
                errors.append(f"{path}: missing required property 'execution' for schema >= 1.1.0")
            elif trial["execution"] is not None:
                errors.append(f"{path}.execution: failed trial must have null execution")
        elif trial.get("execution") is not None:
            errors.append(f"{path}.execution: failed trial must have null execution")
        if trial["error"] is None:
            errors.append(f"{path}.error: failed trial must include an error object")
        return

    if trial["error"] is not None:
        errors.append(f"{path}.error: completed trial must have null error")

    metrics = trial["metrics"]
    output = trial["output"]
    prompt_tokens = metrics["prompt_tokens"]
    generated_tokens = metrics["generated_tokens"]
    prompt_eval_ms = metrics["prompt_evaluation_ms"]
    prompt_rate = metrics["prompt_tokens_per_second"]
    ttft_ms = metrics["time_to_first_token_ms"]
    gen_ms = metrics["generation_ms"]
    gen_rate = metrics["generation_tokens_per_second"]

    if generated_tokens > max_tokens:
        errors.append(
            f"{path}.metrics.generated_tokens: {generated_tokens} exceeds configuration.max_tokens ({max_tokens})"
        )
    if output["stop_reason"] == "token_limit" and generated_tokens != max_tokens:
        errors.append(
            f"{path}.output.stop_reason: 'token_limit' requires generated_tokens == max_tokens ({max_tokens}), got {generated_tokens}"
        )

    # Null rules and rate recomputation.
    if prompt_eval_ms <= 0:
        if prompt_rate is not None:
            errors.append(
                f"{path}.metrics.prompt_tokens_per_second: must be null when prompt_evaluation_ms <= 0"
            )
    else:
        expected_prompt_rate = prompt_tokens / (prompt_eval_ms / 1000.0)
        if prompt_rate is None:
            errors.append(
                f"{path}.metrics.prompt_tokens_per_second: must not be null when prompt_evaluation_ms > 0"
            )
        elif not _close(prompt_rate, expected_prompt_rate):
            errors.append(
                f"{path}.metrics.prompt_tokens_per_second: got {prompt_rate}, expected {expected_prompt_rate}"
            )

    if generated_tokens == 0:
        if ttft_ms is not None:
            errors.append(
                f"{path}.metrics.time_to_first_token_ms: must be null when generated_tokens == 0"
            )
    else:
        if ttft_ms is None:
            errors.append(
                f"{path}.metrics.time_to_first_token_ms: must not be null when generated_tokens >= 1"
            )

    if generated_tokens < 2:
        if gen_ms is not None:
            errors.append(
                f"{path}.metrics.generation_ms: must be null when generated_tokens < 2"
            )
        if gen_rate is not None:
            errors.append(
                f"{path}.metrics.generation_tokens_per_second: must be null when generated_tokens < 2"
            )
    else:
        if gen_ms is None:
            errors.append(
                f"{path}.metrics.generation_ms: must not be null when generated_tokens >= 2"
            )
        elif gen_ms <= 0:
            if gen_rate is not None:
                errors.append(
                    f"{path}.metrics.generation_tokens_per_second: must be null when generation_ms <= 0"
                )
        else:
            expected_gen_rate = (generated_tokens - 1) / (gen_ms / 1000.0)
            if gen_rate is None:
                errors.append(
                    f"{path}.metrics.generation_tokens_per_second: must not be null when generated_tokens >= 2 and generation_ms > 0"
                )
            elif not _close(gen_rate, expected_gen_rate):
                errors.append(
                    f"{path}.metrics.generation_tokens_per_second: got {gen_rate}, expected {expected_gen_rate}"
                )

    effective_backend = backend_name
    if config_execution is not None:
        effective_backend = config_execution["backend"]

    if effective_backend == "cpu" and metrics["peak_vram_bytes"] is not None:
        errors.append(f"{path}.metrics.peak_vram_bytes: must be null on CPU backend")

    peak_rss = metrics["peak_rss_bytes"]
    for name in ("rss_before_bytes", "rss_loaded_bytes"):
        rss = trial["memory"][name]
        if peak_rss is not None and rss is not None and peak_rss < rss:
            errors.append(f"{path}.metrics.peak_rss_bytes: {peak_rss} is below memory.{name} ({rss})")

    # Schema 1.1.0+ execution report and GPU memory telemetry checks.
    if "execution" in trial:
        if trial["execution"] is None:
            errors.append(f"{path}.execution: completed trial must not have null execution")
        else:
            _validate_execution_report(
                trial["execution"], config_execution, f"{path}.execution", errors
            )
    elif require_v1_1:
        errors.append(f"{path}: missing required property 'execution' for schema >= 1.1.0")

    if "gpu" in trial["memory"]:
        _validate_gpu_memory(
            trial["memory"]["gpu"],
            metrics["peak_vram_bytes"],
            effective_backend,
            f"{path}.memory.gpu",
            errors,
        )
    elif require_v1_1:
        errors.append(f"{path}.memory: missing required property 'gpu' for schema >= 1.1.0")

    # output.text / output.text_base64 consistency.
    text_base64 = output["text_base64"]
    if text_base64 is not None:
        try:
            raw_bytes = base64.b64decode(text_base64.encode("ascii"), validate=True)
        except (binascii.Error, ValueError) as exc:
            errors.append(f"{path}.output.text_base64: invalid base64: {exc}")
        else:
            try:
                raw_bytes.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                expected_text = raw_bytes.decode("utf-8", errors="replace")
                if output["text"] != expected_text:
                    errors.append(
                        f"{path}.output.text: does not match U+FFFD-replaced decoding of text_base64"
                    )
            else:
                errors.append(
                    f"{path}.output.text_base64: must be null when output bytes are valid UTF-8"
                )


def validate_semantics(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    _, minor, _ = _parse_schema_version(doc["schema_version"])
    require_v1_1 = minor >= 1

    started = _parse_utc_timestamp(doc["started_at"], "$.started_at", errors)
    completed = _parse_utc_timestamp(doc["completed_at"], "$.completed_at", errors)
    if started is not None and completed is not None and completed < started:
        errors.append("$.completed_at: completed_at must not precede started_at")

    if doc["quantleak"]["git_revision"] is None and doc["quantleak"]["git_dirty"] is not None:
        errors.append("$.quantleak.git_dirty: must be null when git_revision is null")

    filename = doc["model"]["filename"]
    if filename in {".", ".."} or "/" in filename or "\\" in filename:
        errors.append(f"$.model.filename: must be a bare filename, got {filename!r}")

    config = doc["configuration"]
    if "\x00" in config["prompt"]:
        errors.append("$.configuration.prompt: must not contain a NUL character")
    if config["max_tokens"] > config["context_length"]:
        errors.append(
            f"$.configuration.max_tokens: {config['max_tokens']} exceeds context_length ({config['context_length']})"
        )

    config_execution: dict[str, Any] | None = config.get("execution")
    if config_execution is not None:
        _validate_execution_options(config_execution, "$.configuration.execution", errors)
    elif require_v1_1:
        errors.append(
            "$.configuration: missing required property 'execution' for schema >= 1.1.0"
        )
    if minor >= 2:
        if doc.get("environment") is None:
            errors.append("$.environment: required for schema >= 1.2.0")
        elif config_execution is not None:
            environment_rules.validate_environment(
                doc["environment"], doc, "$.environment", errors
            )

    trials = doc["trials"]
    warmup_trials = doc["warmup_trials"]
    if len(trials) != config["repetitions"]:
        errors.append(
            f"$.trials: length {len(trials)} does not match configuration.repetitions ({config['repetitions']})"
        )
    if len(warmup_trials) != config["warmup"]:
        errors.append(
            f"$.warmup_trials: length {len(warmup_trials)} does not match configuration.warmup ({config['warmup']})"
        )

    completed_trials = [t for t in trials if t["status"] == "completed"]
    failed_trials = [t for t in trials if t["status"] == "failed"]

    agg = doc["aggregate"]
    if agg["completed_trials"] != len(completed_trials):
        errors.append(
            f"$.aggregate.completed_trials: got {agg['completed_trials']}, expected {len(completed_trials)}"
        )
    if agg["failed_trials"] != len(failed_trials):
        errors.append(
            f"$.aggregate.failed_trials: got {agg['failed_trials']}, expected {len(failed_trials)}"
        )
    if agg["completed_trials"] + agg["failed_trials"] != len(trials):
        errors.append(
            "$.aggregate: completed_trials + failed_trials must equal len(trials)"
        )
    if agg["completed_trials"] + agg["failed_trials"] != config["repetitions"]:
        errors.append(
            "$.aggregate: completed_trials + failed_trials must equal configuration.repetitions"
        )

    first_completed = completed_trials[0] if completed_trials else None
    avail = doc["measurement_availability"]
    backend = doc["backend"]
    backend_name = backend["name"] if isinstance(backend, dict) else None

    if first_completed is None:
        for field in ("name", "architecture", "quantization"):
            if doc["model"][field] is not None:
                errors.append(
                    f"$.model.{field}: must be null when no measured trial completed"
                )
        if backend is not None:
            errors.append("$.backend: must be null when no measured trial completed")
        if config["threads"] is not None:
            errors.append(
                "$.configuration.threads: must be null when no measured trial completed"
            )
        if config["batch_threads"] is not None:
            errors.append(
                "$.configuration.batch_threads: must be null when no measured trial completed"
            )
        for key in ("timing", "process_memory", "gpu_memory"):
            if avail[key]["status"] != "unavailable":
                errors.append(
                    f"$.measurement_availability.{key}.status: must be 'unavailable' when no measured trial completed"
                )
    else:
        if doc["model"]["quantization"] is None:
            errors.append("$.model.quantization: must not be null when a measured trial completed")
        if backend is None:
            errors.append("$.backend: must not be null when a measured trial completed")
        else:
            if "execution" in backend:
                _validate_execution_report(
                    backend["execution"], config_execution, "$.backend.execution", errors
                )
                if backend["name"] != backend["execution"]["backend"]:
                    errors.append(
                        f"$.backend.name: {backend['name']!r} does not match backend.execution.backend ({backend['execution']['backend']!r})"
                    )
            elif require_v1_1:
                errors.append(
                    "$.backend: missing required property 'execution' for schema >= 1.1.0"
                )
        if config["threads"] is None:
            errors.append(
                "$.configuration.threads: must not be null when a measured trial completed"
            )
        if config["batch_threads"] is None:
            errors.append(
                "$.configuration.batch_threads: must not be null when a measured trial completed"
            )
        if avail["timing"]["status"] != "available":
            errors.append(
                "$.measurement_availability.timing.status: must be 'available' when a measured trial completed"
            )

        first_peak_rss = first_completed["metrics"]["peak_rss_bytes"]
        if first_peak_rss is not None and avail["process_memory"]["status"] != "available":
            errors.append(
                "$.measurement_availability.process_memory.status: must be 'available' when first completed trial reports peak_rss_bytes"
            )
        if first_peak_rss is None and avail["process_memory"]["status"] == "available":
            errors.append(
                "$.measurement_availability.process_memory.status: must not be 'available' when first completed trial has null peak_rss_bytes"
            )

        first_peak_vram = first_completed["metrics"]["peak_vram_bytes"]
        if first_peak_vram is not None and avail["gpu_memory"]["status"] != "available":
            errors.append(
                "$.measurement_availability.gpu_memory.status: must be 'available' when first completed trial reports peak_vram_bytes"
            )
        if first_peak_vram is None and avail["gpu_memory"]["status"] == "available":
            errors.append(
                "$.measurement_availability.gpu_memory.status: must not be 'available' when first completed trial has null peak_vram_bytes"
            )
        if backend_name == "cpu" and avail["gpu_memory"]["status"] != "unsupported":
            errors.append(
                "$.measurement_availability.gpu_memory.status: must be 'unsupported' for CPU backend"
            )

    for idx, trial in enumerate(trials):
        _validate_trial_semantics(
            trial,
            f"$.trials[{idx}]",
            idx,
            config["max_tokens"],
            backend_name,
            config_execution,
            require_v1_1,
            errors,
        )
    for idx, trial in enumerate(warmup_trials):
        _validate_trial_semantics(
            trial,
            f"$.warmup_trials[{idx}]",
            idx,
            config["max_tokens"],
            backend_name,
            config_execution,
            require_v1_1,
            errors,
        )

    # Recompute all aggregate statistics independently from completed measured trials.
    agg_metrics = agg["metrics"]
    for name in METRIC_NAMES:
        values = sorted(
            float(t["metrics"][name])
            for t in completed_trials
            if t["metrics"][name] is not None
        )
        stat = agg_metrics[name]
        stat_path = f"$.aggregate.metrics.{name}"

        if stat["count"] != len(values):
            errors.append(
                f"{stat_path}.count: got {stat['count']}, expected {len(values)}"
            )
            continue

        if not values:
            for field in ("median", "min", "max"):
                if stat[field] is not None:
                    errors.append(
                        f"{stat_path}.{field}: must be null when count is 0"
                    )
            continue

        expected_min = values[0]
        expected_max = values[-1]
        mid = len(values) // 2
        if len(values) % 2 == 1:
            expected_median = values[mid]
        else:
            expected_median = (values[mid - 1] + values[mid]) / 2.0

        for field, expected in (
            ("median", expected_median),
            ("min", expected_min),
            ("max", expected_max),
        ):
            actual = stat[field]
            if actual is None:
                errors.append(f"{stat_path}.{field}: must not be null when count > 0")
            elif not _close(float(actual), expected):
                errors.append(
                    f"{stat_path}.{field}: got {actual}, expected {expected}"
                )

    return errors


def validate_document(doc: Any, schema: dict[str, Any]) -> list[str]:
    schema_errors = validate_against_schema(doc, schema)
    if schema_errors:
        return schema_errors
    return validate_semantics(doc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a QuantLeak benchmark result JSON file."
    )
    parser.add_argument("result", help="Path to the benchmark result JSON file")
    parser.add_argument(
        "--schema",
        type=Path,
        default=default_schema_path(),
        help="Path to the JSON Schema file (default: schemas/benchmark-result-v1.schema.json)",
    )
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 1

    try:
        schema = load_json_strict(args.schema)
        check_schema_supported(schema)
    except (OSError, ValueError, SchemaError) as exc:
        print(f"Schema error: {exc}", file=sys.stderr)
        return 1

    try:
        document = load_json_strict(Path(args.result))
    except (OSError, ValueError) as exc:
        print(f"Input error: {exc}", file=sys.stderr)
        return 1

    try:
        errors = validate_document(document, schema)
    except SchemaError as exc:
        print(f"Schema error: {exc}", file=sys.stderr)
        return 1

    if errors:
        for err in errors:
            print(f"Validation error: {err}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
