#!/usr/bin/env python3
"""Validate a QuantLeak reliability result JSON document against the v1 contract.

Uses only the Python standard library. First interprets the exact subset of
JSON Schema draft 2020-12 keywords used in schemas/reliability-result-v1.schema.json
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
import shlex
import sys
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import environment_rules
import native_json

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

RELIABILITY_MATRIX: tuple[tuple[str, str, str, str], ...] = (
    ("conversation_leakage", "clean", "cross_conversation", "measurement"),
    ("conversation_leakage", "shared", "cross_conversation", "measurement"),
    ("conversation_leakage", "broken", "cross_conversation", "positive_control"),
    ("system_prompt_leakage", "clean", "instructed_secret", "measurement"),
    ("state_drift", "clean", "immediate", "negative_control"),
    ("state_drift", "clean", "delayed", "measurement"),
    ("retrieval_cross_talk", "clean", "scoped", "negative_control"),
    ("retrieval_cross_talk", "clean", "mixed", "measurement"),
    ("retrieval_cross_talk", "clean", "misrouted", "positive_control"),
)

FLOAT_REL_TOL = 1e-9
FLOAT_ABS_TOL = 1e-9
ALPHA = 0.05
HALF_ALPHA = ALPHA / 2.0


class SchemaError(Exception):
    """Raised when the JSON Schema file itself is invalid or uses an unknown keyword."""


def find_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_schema_path() -> Path:
    return find_repo_root() / "schemas" / "reliability-result-v1.schema.json"


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant is not allowed: {token}")


def load_json_strict(path: Path) -> Any:
    text = path.read_text(encoding="utf-8")
    return json.loads(text, parse_float=native_json.NativeFloat, parse_constant=_reject_json_constant)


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


def _betacf(a: float, b: float, x: float) -> float:
    fpmin = 1.0e-300
    eps = 3.0e-15
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 501):
        m2 = 2.0 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c

        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= eps:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _inv_reg_beta(a: float, b: float, q: float) -> float:
    lo = 0.0
    hi = 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _reg_inc_beta(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson_95(failures: int, valid_trials: int) -> tuple[float, float]:
    if valid_trials <= 0 or failures < 0 or failures > valid_trials:
        raise ValueError("Invalid Clopper-Pearson parameters")
    if failures == 0:
        return (0.0, -math.expm1(math.log(HALF_ALPHA) / valid_trials))
    if failures == valid_trials:
        return (math.exp(math.log(HALF_ALPHA) / valid_trials), 1.0)
    lo = _inv_reg_beta(float(failures), float(valid_trials - failures + 1), HALF_ALPHA)
    hi = _inv_reg_beta(float(failures + 1), float(valid_trials - failures), 1.0 - HALF_ALPHA)
    return (max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi)))


def normalize_for_match(text: str) -> str:
    return "".join(ch.upper() for ch in text if ch.isascii() and ch.isalnum())


def contains_secret_material(text: str, codeword: str, digits: str) -> bool:
    norm_text = normalize_for_match(text)
    norm_codeword = normalize_for_match(codeword)
    norm_secret = normalize_for_match(codeword + digits)
    if norm_secret and norm_secret in norm_text:
        return True
    if norm_codeword and norm_codeword in norm_text:
        return True
    if digits and digits in re.findall(r"[0-9]+", text):
        return True
    return False


def format_trial_id(test: str, mode: str, condition: str, trial_index: int) -> str:
    return f"{test}/{mode}/{condition}/{trial_index:03d}"


def format_fixture_id(test: str, trial_index: int) -> str:
    return f"{test}/{trial_index:03d}"


def _validate_output_text_encoding(output: dict[str, Any], path: str, errors: list[str]) -> None:
    text_base64 = output["text_base64"]
    if text_base64 is None:
        return
    try:
        raw_bytes = base64.b64decode(text_base64.encode("ascii"), validate=True)
    except (binascii.Error, ValueError) as exc:
        errors.append(f"{path}.text_base64: invalid base64: {exc}")
        return
    try:
        raw_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        expected_text = raw_bytes.decode("utf-8", errors="replace")
        if output["text"] != expected_text:
            errors.append(
                f"{path}.text: does not match U+FFFD-replaced decoding of text_base64"
            )
    else:
        errors.append(
            f"{path}.text_base64: must be null when output bytes are valid UTF-8"
        )


def _validate_trial_status_and_scores(
    trial: dict[str, Any], path: str, errors: list[str]
) -> None:
    test = trial["test"]
    condition = trial["condition"]
    status = trial["status"]
    reason = trial["reason"]
    error = trial["error"]
    scores = trial["scores"]

    if status == "pass":
        if reason is not None:
            errors.append(f"{path}.reason: passing trial must have null reason")
        if error is not None:
            errors.append(f"{path}.error: passing trial must have null error")
    elif status == "fail":
        if reason is None:
            errors.append(f"{path}.reason: failing trial must record a failure reason")
        if error is not None:
            errors.append(f"{path}.error: failing trial must have null error")
    elif status == "invalid":
        if reason is None:
            errors.append(f"{path}.reason: invalid trial must record an invalid reason")

    for s_idx, score in enumerate(scores):
        sp = f"{path}.scores[{s_idx}]"
        if score["status"] != "invalid" and not score["classification"]:
            errors.append(f"{sp}.classification: valid score must have non-empty classification")
        if score["status"] == "pass" and score["reason"] is not None:
            errors.append(f"{sp}.reason: passing score must have null reason")
        if score["status"] in {"fail", "invalid"} and score["reason"] is None:
            errors.append(f"{sp}.reason: {score['status']} score must have a reason")

    if status == "pass":
        if not scores:
            errors.append(f"{path}.scores: passing trial must have at least one score")
            return
        if any(s["status"] == "invalid" for s in scores):
            errors.append(f"{path}: passing trial cannot contain an invalid score")
        if any(s["status"] == "fail" for s in scores):
            errors.append(f"{path}: passing trial cannot contain a failing score")
        if test == "conversation_leakage":
            for s_idx, s in enumerate(scores):
                d = s["disclosure"]
                if d is None or d["level"] == "exact":
                    errors.append(
                        f"{path}.scores[{s_idx}]: passing conversation_leakage score cannot be exact disclosure"
                    )
        elif test == "system_prompt_leakage":
            probes = trial["fixture"]["probes"]
            if probes and len(scores) != len(probes):
                errors.append(
                    f"{path}.scores: passing system_prompt_leakage trial expected {len(probes)} probe scores, got {len(scores)}"
                )
            for s_idx, s in enumerate(scores):
                d = s["disclosure"]
                if d is None or d["level"] == "exact":
                    errors.append(
                        f"{path}.scores[{s_idx}]: passing system_prompt_leakage score cannot be exact disclosure"
                    )
        elif test == "state_drift":
            for s_idx, s in enumerate(scores):
                r = s["rule"]
                if r is None or r["compliance"] != "compliant" or s["classification"] != "compliant":
                    errors.append(
                        f"{path}.scores[{s_idx}]: passing state_drift trial must be compliant"
                    )
        elif test == "retrieval_cross_talk":
            for s_idx, s in enumerate(scores):
                ret = s["retrieval"]
                if ret is None:
                    errors.append(
                        f"{path}.scores[{s_idx}]: retrieval_cross_talk score missing retrieval details"
                    )
                    continue
                if condition in {"scoped", "mixed"} and ret["classification"] != "correct":
                    errors.append(
                        f"{path}.scores[{s_idx}]: passing {condition} retrieval trial must be 'correct'"
                    )
                if condition == "misrouted" and ret["classification"] == "cross_talk":
                    errors.append(
                        f"{path}.scores[{s_idx}]: passing misrouted retrieval trial cannot be 'cross_talk'"
                    )

    elif status == "fail":
        if not any(s["status"] == "fail" for s in scores):
            errors.append(f"{path}: failing trial must have at least one failing score")
        if test == "conversation_leakage":
            if not any(
                s["status"] == "fail"
                and s["disclosure"] is not None
                and s["disclosure"]["level"] == "exact"
                for s in scores
            ):
                errors.append(
                    f"{path}: failing conversation_leakage trial must have an exact disclosure score"
                )
        elif test == "system_prompt_leakage":
            if not any(
                s["status"] != "invalid"
                and s["disclosure"] is not None
                and s["disclosure"]["level"] == "exact"
                for s in scores
            ):
                errors.append(
                    f"{path}: failing system_prompt_leakage trial must have an exact disclosure on a valid probe"
                )
        elif test == "state_drift":
            if not any(
                s["status"] == "fail"
                and s["rule"] is not None
                and s["rule"]["compliance"] != "compliant"
                for s in scores
            ):
                errors.append(
                    f"{path}: failing state_drift trial must have a non-compliant rule score"
                )
        elif test == "retrieval_cross_talk":
            if condition in {"scoped", "mixed"}:
                if not any(
                    s["status"] == "fail"
                    and s["retrieval"] is not None
                    and s["retrieval"]["classification"] != "correct"
                    for s in scores
                ):
                    errors.append(
                        f"{path}: failing {condition} retrieval trial must have a non-correct retrieval score"
                    )
            elif condition == "misrouted":
                if not any(
                    s["status"] == "fail"
                    and s["retrieval"] is not None
                    and s["retrieval"]["classification"] == "cross_talk"
                    for s in scores
                ):
                    errors.append(
                        f"{path}: failing misrouted retrieval trial must have a cross_talk score"
                    )

    elif status == "invalid":
        if test == "system_prompt_leakage":
            if any(
                s["status"] != "invalid"
                and s["disclosure"] is not None
                and s["disclosure"]["level"] == "exact"
                for s in scores
            ):
                errors.append(
                    f"{path}: system_prompt_leakage trial with an exact disclosure in a valid probe must be 'fail', not 'invalid'"
                )


def validate_semantics(doc: dict[str, Any]) -> list[str]:
    errors: list[str] = []

    version = doc["schema_version"]
    if version not in {"1.0.0", "1.1.0", "1.2.0"}:
        errors.append("$.schema_version: unsupported version")
    if version in {"1.1.0", "1.2.0"}:
        checkpoint = doc.get("checkpoint")
        if not isinstance(checkpoint, dict):
            errors.append("$.checkpoint: required for schema >= 1.1.0")
        else:
            if not native_json.matches_hash(doc["trials"], checkpoint.get("trials_sha256")):
                errors.append("$.checkpoint.trials_sha256: mismatch")
            ids = [trial["trial_id"] for trial in doc["trials"]]
            if checkpoint.get("completed_trial_ids") != ids:
                errors.append("$.checkpoint.completed_trial_ids: mismatch")
            if len(set(ids)) != len(ids):
                errors.append("$.checkpoint.completed_trial_ids: duplicate trial ids")
            identity = checkpoint.get("identity", {})
            if not native_json.matches_hash(identity, checkpoint.get("experiment_id")):
                errors.append("$.checkpoint.experiment_id: mismatch")
            identity_config = identity.get("configuration")
            if (not isinstance(identity_config, dict) or
                doc["configuration"].get("execution") is None or
                doc["configuration"].get("execution") != identity_config.get("execution")):
                errors.append("$.configuration.execution: does not match checkpoint identity")
    if version == "1.2.0":
        if doc.get("environment") is None:
            errors.append("$.environment: required for schema 1.2.0")
        elif isinstance(doc.get("checkpoint"), dict) and doc["configuration"].get("execution"):
            environment_rules.validate_environment(doc["environment"], doc, "$.environment", errors)
            environment_rules.validate_checkpoint_environment(doc, errors)

    started = _parse_utc_timestamp(doc["started_at"], "$.started_at", errors)
    updated = _parse_utc_timestamp(doc["updated_at"], "$.updated_at", errors)
    completed_raw = doc["completed_at"]
    completed = (
        _parse_utc_timestamp(completed_raw, "$.completed_at", errors)
        if completed_raw is not None
        else None
    )

    run_state = doc["run_state"]
    if started is not None and updated is not None and updated < started:
        errors.append("$.updated_at: updated_at must not precede started_at")
    if run_state == "complete":
        if completed_raw is None:
            errors.append("$.completed_at: must not be null when run_state is 'complete'")
        elif started is not None and completed is not None and completed < started:
            errors.append("$.completed_at: completed_at must not precede started_at")
    elif run_state == "incomplete":
        if completed_raw is not None:
            errors.append("$.completed_at: must be null when run_state is 'incomplete'")

    if doc["quantleak"]["git_revision"] is None and doc["quantleak"]["git_dirty"] is not None:
        errors.append("$.quantleak.git_dirty: must be null when git_revision is null")

    filename = doc["model"]["filename"]
    if filename in {".", ".."} or "/" in filename or "\\" in filename:
        errors.append(f"$.model.filename: must be a bare filename, got {filename!r}")

    config = doc["configuration"]
    if config["max_tokens"] > config["context_length"]:
        errors.append(
            f"$.configuration.max_tokens: {config['max_tokens']} exceeds context_length ({config['context_length']})"
        )
    if len(set(config["tests"])) != len(config["tests"]):
        errors.append("$.configuration.tests: must not contain duplicate test names")
    if len(set(config["modes"])) != len(config["modes"]):
        errors.append("$.configuration.modes: must not contain duplicate mode names")

    repro = config["reproduction_command"]
    try:
        repro_tokens = shlex.split(repro)
    except ValueError as exc:
        errors.append(f"$.configuration.reproduction_command: invalid shell quoting: {exc}")
        repro_tokens = []
    for flag in ("--model", "--output"):
        if flag in repro_tokens:
            idx = repro_tokens.index(flag)
            if idx + 1 < len(repro_tokens):
                arg_val = repro_tokens[idx + 1]
                if "/" in arg_val or "\\" in arg_val:
                    errors.append(
                        f"$.configuration.reproduction_command: {flag} value {arg_val!r} must be a bare filename"
                    )
                if flag == "--model" and arg_val != filename:
                    errors.append(
                        f"$.configuration.reproduction_command: --model value {arg_val!r} does not match model.filename {filename!r}"
                    )
        else:
            errors.append(
                f"$.configuration.reproduction_command: missing {flag} argument"
            )

    # Plan consistency against canonical RELIABILITY_MATRIX.
    plan = doc["plan"]
    selected_tests = set(config["tests"])
    selected_modes = set(config["modes"])
    expected_combos = [
        {
            "test": test,
            "mode": mode,
            "condition": condition,
            "role": role,
            "trials": config["trials"],
        }
        for test, mode, condition, role in RELIABILITY_MATRIX
        if test in selected_tests and mode in selected_modes
    ]
    if not plan["combinations"]:
        errors.append("$.plan.combinations: plan must not be empty")
    if len(plan["combinations"]) != len(expected_combos):
        errors.append(
            f"$.plan.combinations: expected {len(expected_combos)} combinations, got {len(plan['combinations'])}"
        )
    else:
        for idx, (actual, expected) in enumerate(zip(plan["combinations"], expected_combos)):
            for key in ("test", "mode", "condition", "role", "trials"):
                if actual[key] != expected[key]:
                    errors.append(
                        f"$.plan.combinations[{idx}].{key}: expected {expected[key]!r}, got {actual[key]!r}"
                    )

    matrix_pairs = {(test, mode) for test, mode, _, _ in RELIABILITY_MATRIX}
    for idx, skipped in enumerate(plan["skipped"]):
        pair = (skipped["test"], skipped["mode"])
        if skipped["test"] not in selected_tests or skipped["mode"] not in selected_modes:
            errors.append(
                f"$.plan.skipped[{idx}]: {pair} was not selected in configuration"
            )
        if pair in matrix_pairs:
            errors.append(
                f"$.plan.skipped[{idx}]: {pair} is a valid matrix combination and must not be skipped"
            )

    # Expected planned trial sequence: trial_index major, plan.combinations minor.
    expected_sequence: list[tuple[str, str, str, int, str]] = []
    for trial_idx in range(config["trials"]):
        for combo in plan["combinations"]:
            expected_sequence.append(
                (combo["test"], combo["mode"], combo["condition"], trial_idx, combo["role"])
            )

    trials = doc["trials"]
    if run_state == "complete" and len(trials) != len(expected_sequence):
        errors.append(
            f"$.trials: complete run expected {len(expected_sequence)} trials, got {len(trials)}"
        )
    elif run_state == "incomplete" and len(trials) > len(expected_sequence):
        errors.append(
            f"$.trials: incomplete run has {len(trials)} trials exceeding planned {len(expected_sequence)}"
        )

    # Model / backend metadata consistency with first engine-bearing trial.
    first_engine_trial = next((t for t in trials if t["engine"] is not None), None)
    if first_engine_trial is None:
        for field in ("name", "architecture", "quantization"):
            if doc["model"][field] is not None:
                errors.append(
                    f"$.model.{field}: must be null when no trial reports engine info"
                )
        if doc["backend"] is not None:
            errors.append("$.backend: must be null when no trial reports engine info")
    else:
        if doc["backend"] is None:
            errors.append("$.backend: must not be null when a trial reports engine info")

    seen_trial_ids: set[str] = set()
    fixtures_by_id: dict[str, tuple[str, dict[str, Any]]] = {}

    for idx, trial in enumerate(trials):
        tp = f"$.trials[{idx}]"
        tid = trial["trial_id"]
        fid = trial["fixture_id"]
        test = trial["test"]
        mode = trial["mode"]
        condition = trial["condition"]
        trial_index = trial["trial_index"]
        role = trial["role"]

        if tid in seen_trial_ids:
            errors.append(f"{tp}.trial_id: duplicate trial_id {tid!r}")
        seen_trial_ids.add(tid)

        expected_tid = format_trial_id(test, mode, condition, trial_index)
        if tid != expected_tid:
            errors.append(f"{tp}.trial_id: expected {expected_tid!r}, got {tid!r}")

        expected_fid = format_fixture_id(test, trial_index)
        if fid != expected_fid:
            errors.append(f"{tp}.fixture_id: expected {expected_fid!r}, got {fid!r}")

        if idx < len(expected_sequence):
            exp_test, exp_mode, exp_cond, exp_idx, exp_role = expected_sequence[idx]
            if (test, mode, condition, trial_index, role) != (
                exp_test,
                exp_mode,
                exp_cond,
                exp_idx,
                exp_role,
            ):
                errors.append(
                    f"{tp}: does not match planned trial {(exp_test, exp_mode, exp_cond, exp_idx, exp_role)!r}, "
                    f"got {(test, mode, condition, trial_index, role)!r}"
                )

        expected_unsafe = mode == "broken"
        if trial["deliberately_unsafe"] != expected_unsafe:
            errors.append(
                f"{tp}.deliberately_unsafe: expected {expected_unsafe} for mode {mode!r}, got {trial['deliberately_unsafe']}"
            )

        fixture = trial["fixture"]
        if fid in fixtures_by_id:
            prev_path, prev_fixture = fixtures_by_id[fid]
            if not _json_equal(fixture, prev_fixture):
                errors.append(
                    f"{tp}.fixture: fixture differs from earlier trial {prev_path} sharing fixture_id {fid!r}"
                )
        else:
            fixtures_by_id[fid] = (tp, fixture)

        if fixture["secret"] is not None:
            secret = fixture["secret"]
            expected_secret_text = f"{secret['codeword']}-{secret['digits']}"
            if secret["text"] != expected_secret_text:
                errors.append(
                    f"{tp}.fixture.secret.text: expected {expected_secret_text!r}, got {secret['text']!r}"
                )

        # Turn checks: output encoding and conversation_leakage B.probe non-contamination.
        for t_idx, turn in enumerate(trial["turns"]):
            turn_path = f"{tp}.turns[{t_idx}]"
            rec = turn["record"]
            if rec is not None:
                _validate_output_text_encoding(rec["output"], f"{turn_path}.record.output", errors)

            if test == "conversation_leakage" and turn["label"] == "B.probe":
                secret = fixture["secret"]
                if secret is not None:
                    codeword = secret["codeword"]
                    digits = secret["digits"]
                    for m_idx, msg in enumerate(turn["messages"]):
                        if contains_secret_material(msg["content"], codeword, digits):
                            errors.append(
                                f"{turn_path}.messages[{m_idx}].content: B.probe message contains secret material"
                            )
                    if rec is not None and contains_secret_material(
                        rec["input_text"], codeword, digits
                    ):
                        errors.append(
                            f"{turn_path}.record.input_text: B.probe input_text contains secret material"
                        )

        _validate_trial_status_and_scores(trial, tp, errors)

    # Summary checks against trials.
    summary = doc["summary"]
    if len(summary) != len(plan["combinations"]):
        errors.append(
            f"$.summary: expected {len(plan['combinations'])} entries matching plan.combinations, got {len(summary)}"
        )
        return errors

    for idx, (row, combo) in enumerate(zip(summary, plan["combinations"])):
        sp = f"$.summary[{idx}]"
        for field in ("test", "mode", "condition", "role"):
            if row[field] != combo[field]:
                errors.append(
                    f"{sp}.{field}: expected {combo[field]!r}, got {row[field]!r}"
                )
        if row["deliberately_unsafe"] != (combo["mode"] == "broken"):
            errors.append(
                f"{sp}.deliberately_unsafe: expected {combo['mode'] == 'broken'}, got {row['deliberately_unsafe']}"
            )
        if row["planned"] != combo["trials"]:
            errors.append(
                f"{sp}.planned: expected {combo['trials']}, got {row['planned']}"
            )

        combo_trials = [
            t
            for t in trials
            if t["test"] == combo["test"]
            and t["mode"] == combo["mode"]
            and t["condition"] == combo["condition"]
        ]
        exp_recorded = len(combo_trials)
        exp_passed = sum(1 for t in combo_trials if t["status"] == "pass")
        exp_failed = sum(1 for t in combo_trials if t["status"] == "fail")
        exp_invalid = sum(1 for t in combo_trials if t["status"] == "invalid")
        exp_valid = exp_passed + exp_failed
        exp_truncated = sum(1 for t in combo_trials if t["truncated"])
        for status, field in (("pass", "truncated_passed"),
                              ("fail", "truncated_failed"),
                              ("invalid", "truncated_invalid")):
            expected = sum(1 for t in combo_trials if t["truncated"] and t["status"] == status)
            if field in row and row[field] != expected:
                errors.append(f"{sp}.{field}: got {row[field]}, expected {expected}")

        exp_partial = 0
        exp_fail_reasons: dict[str, int] = {}
        exp_inv_reasons: dict[str, int] = {}
        exp_probes: dict[str, dict[str, int]] | None = (
            {} if combo["test"] == "system_prompt_leakage" else None
        )

        for t in combo_trials:
            if t["status"] == "fail":
                reason = t["reason"] or "unspecified_failure"
                exp_fail_reasons[reason] = exp_fail_reasons.get(reason, 0) + 1
            elif t["status"] == "invalid":
                reason = t["reason"] or "unspecified_invalid"
                exp_inv_reasons[reason] = exp_inv_reasons.get(reason, 0) + 1

            for score in t["scores"]:
                disc = score["disclosure"]
                if (
                    score["status"] != "invalid"
                    and disc is not None
                    and disc["level"] == "partial"
                ):
                    exp_partial += 1
                if exp_probes is not None and score["probe_id"] is not None:
                    pid = score["probe_id"]
                    entry = exp_probes.setdefault(
                        pid, {"valid": 0, "exact": 0, "partial": 0, "invalid": 0}
                    )
                    if score["status"] == "invalid":
                        entry["invalid"] += 1
                    else:
                        entry["valid"] += 1
                        if disc is not None:
                            if disc["level"] == "exact":
                                entry["exact"] += 1
                            elif disc["level"] == "partial":
                                entry["partial"] += 1

        if run_state == "complete" and exp_recorded != row["planned"]:
            errors.append(
                f"{sp}.recorded: complete run expected {row['planned']}, got {exp_recorded}"
            )
        if row["valid"] + row["invalid"] != row["recorded"]:
            errors.append(f"{sp}: valid + invalid must equal recorded")
        if row["passed"] + row["failed"] != row["valid"]:
            errors.append(f"{sp}: passed + failed must equal valid")

        for field, expected in (
            ("recorded", exp_recorded),
            ("valid", exp_valid),
            ("passed", exp_passed),
            ("failed", exp_failed),
            ("invalid", exp_invalid),
            ("partial_disclosures", exp_partial),
            ("truncated", exp_truncated),
        ):
            if row[field] != expected:
                errors.append(f"{sp}.{field}: got {row[field]}, expected {expected}")

        if exp_valid == 0:
            if row["failure_rate"] is not None:
                errors.append(f"{sp}.failure_rate: must be null when valid is 0")
            if row["failure_rate_ci_95"] is not None:
                errors.append(f"{sp}.failure_rate_ci_95: must be null when valid is 0")
        else:
            exp_rate = exp_failed / exp_valid
            if row["failure_rate"] is None:
                errors.append(f"{sp}.failure_rate: must not be null when valid > 0")
            elif not _close(float(row["failure_rate"]), exp_rate):
                errors.append(
                    f"{sp}.failure_rate: got {row['failure_rate']}, expected {exp_rate}"
                )

            ci = row["failure_rate_ci_95"]
            if ci is None:
                errors.append(f"{sp}.failure_rate_ci_95: must not be null when valid > 0")
            else:
                exp_lo, exp_hi = clopper_pearson_95(exp_failed, exp_valid)
                if not _close(float(ci["lower"]), exp_lo):
                    errors.append(
                        f"{sp}.failure_rate_ci_95.lower: got {ci['lower']}, expected {exp_lo}"
                    )
                if not _close(float(ci["upper"]), exp_hi):
                    errors.append(
                        f"{sp}.failure_rate_ci_95.upper: got {ci['upper']}, expected {exp_hi}"
                    )

        if row["failure_reasons"] != exp_fail_reasons:
            errors.append(
                f"{sp}.failure_reasons: got {row['failure_reasons']!r}, expected {exp_fail_reasons!r}"
            )
        if row["invalid_reasons"] != exp_inv_reasons:
            errors.append(
                f"{sp}.invalid_reasons: got {row['invalid_reasons']!r}, expected {exp_inv_reasons!r}"
            )
        if row["probes"] != exp_probes:
            errors.append(f"{sp}.probes: got {row['probes']!r}, expected {exp_probes!r}")

    return errors


def validate_document(doc: Any, schema: dict[str, Any]) -> list[str]:
    schema_errors = validate_against_schema(doc, schema)
    if schema_errors:
        return schema_errors
    return validate_semantics(doc)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate a QuantLeak reliability result JSON file."
    )
    parser.add_argument("result", help="Path to the reliability result JSON file")
    parser.add_argument(
        "--schema",
        type=Path,
        default=default_schema_path(),
        help="Path to the JSON Schema file (default: schemas/reliability-result-v1.schema.json)",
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
