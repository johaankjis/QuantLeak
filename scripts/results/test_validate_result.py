from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import validate_result as vr
from test_environment_rules import make_environment


def make_completed_trial(
    index: int,
    *,
    model_load_ms: float = 10.0,
    tokenization_ms: float = 0.5,
    context_setup_ms: float = 2.0,
    prompt_evaluation_ms: float = 20.0,
    prompt_tokens: int = 10,
    generated_tokens: int = 5,
    ttft_ms: float | None = 25.0,
    generation_ms: float | None = 80.0,
    total_ms: float = 120.0,
    peak_rss_bytes: int | None = 500_000_000,
    peak_vram_bytes: int | None = None,
    text: str = "hello",
    text_base64: str | None = None,
    stop_reason: str = "end_of_generation",
) -> dict:
    prompt_rate = (
        prompt_tokens / (prompt_evaluation_ms / 1000.0)
        if prompt_evaluation_ms > 0
        else None
    )
    if generated_tokens < 2:
        generation_ms = None
        gen_rate = None
    elif generation_ms is not None and generation_ms > 0:
        gen_rate = (generated_tokens - 1) / (generation_ms / 1000.0)
    else:
        gen_rate = None
    if generated_tokens == 0:
        ttft_ms = None

    return {
        "index": index,
        "status": "completed",
        "metrics": {
            "model_load_ms": model_load_ms,
            "tokenization_ms": tokenization_ms,
            "context_setup_ms": context_setup_ms,
            "prompt_evaluation_ms": prompt_evaluation_ms,
            "prompt_tokens_per_second": prompt_rate,
            "time_to_first_token_ms": ttft_ms,
            "generation_ms": generation_ms,
            "generation_tokens_per_second": gen_rate,
            "total_ms": total_ms,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": generated_tokens,
            "peak_rss_bytes": peak_rss_bytes,
            "peak_vram_bytes": peak_vram_bytes,
        },
        "memory": {
            "rss_before_bytes": 10_000_000,
            "rss_loaded_bytes": 490_000_000,
            "rss_loaded_anonymous_bytes": 50_000_000,
            "rss_loaded_file_bytes": 440_000_000,
        },
        "output": {
            "text": text,
            "text_base64": text_base64,
            "stop_reason": stop_reason,
        },
        "error": None,
    }


def make_failed_trial(
    index: int,
    *,
    kind: str = "inference_error",
    message: str = "failed",
    exit_code: int | None = 1,
    signal: int | None = None,
) -> dict:
    return {
        "index": index,
        "status": "failed",
        "metrics": None,
        "memory": None,
        "output": None,
        "error": {
            "kind": kind,
            "message": message,
            "exit_code": exit_code,
            "signal": signal,
        },
    }


def recompute_aggregate(trials: list[dict]) -> dict:
    completed = [t for t in trials if t["status"] == "completed"]
    failed = [t for t in trials if t["status"] == "failed"]
    metrics: dict[str, dict] = {}
    for name in vr.METRIC_NAMES:
        vals = sorted(
            float(t["metrics"][name])
            for t in completed
            if t["metrics"][name] is not None
        )
        if not vals:
            metrics[name] = {"count": 0, "median": None, "min": None, "max": None}
        else:
            mid = len(vals) // 2
            med = vals[mid] if len(vals) % 2 == 1 else (vals[mid - 1] + vals[mid]) / 2.0
            metrics[name] = {
                "count": len(vals),
                "median": med,
                "min": vals[0],
                "max": vals[-1],
            }
    return {
        "completed_trials": len(completed),
        "failed_trials": len(failed),
        "metrics": metrics,
    }


def make_valid_document(
    trials: list[dict] | None = None,
    warmup_trials: list[dict] | None = None,
) -> dict:
    if trials is None:
        trials = [
            make_completed_trial(0, model_load_ms=10.0, total_ms=100.0, generation_ms=40.0),
            make_completed_trial(1, model_load_ms=20.0, total_ms=120.0, generation_ms=80.0),
            make_completed_trial(2, model_load_ms=15.0, total_ms=110.0, generation_ms=50.0),
        ]
    if warmup_trials is None:
        warmup_trials = [make_completed_trial(0, model_load_ms=99.0, total_ms=999.0)]

    completed = [t for t in trials if t["status"] == "completed"]
    has_completed = bool(completed)
    first_peak_rss = completed[0]["metrics"]["peak_rss_bytes"] if has_completed else None

    return {
        "schema_version": "1.0.0",
        "quantleak": {
            "version": "0.2.0",
            "git_revision": "0123456789abcdef0123456789abcdef01234567",
            "git_dirty": False,
            "compiler": "GNU 14.4.0",
            "build_type": "Release",
        },
        "llama_cpp": {
            "revision": "7b923e60af99239b876f33c192b736623ab573cf",
        },
        "started_at": "2026-01-01T00:00:00.000Z",
        "completed_at": "2026-01-01T00:00:05.250Z",
        "model": {
            "filename": "Qwen3-0.6B-Q8_0.gguf",
            "size_bytes": 639446688,
            "sha256": "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031",
            "name": "Qwen3-0.6B" if has_completed else None,
            "architecture": "qwen3" if has_completed else None,
            "quantization": "Q8_0" if has_completed else None,
        },
        "hardware": {
            "architecture": "x86_64",
            "cpu_model": "Example CPU",
            "physical_cores": 4,
            "logical_cpus": 8,
            "usable_cpus": 4,
            "total_memory_bytes": 16_000_000_000,
            "available_memory_bytes": 10_000_000_000,
            "load_average_1m": 0.5,
        },
        "operating_system": {
            "name": "Linux",
            "distribution": "Debian GNU/Linux 12 (bookworm)",
            "kernel_release": "6.1.0",
        },
        "backend": (
            {
                "name": "cpu",
                "gpu_offload_supported": False,
                "system_info": "CPU : AVX2 = 1",
            }
            if has_completed
            else None
        ),
        "configuration": {
            "prompt": "Hello",
            "repetitions": len(trials),
            "warmup": len(warmup_trials),
            "context_length": 2048,
            "max_tokens": 64,
            "seed": 42,
            "threads_requested": None,
            "threads": 4 if has_completed else None,
            "batch_threads": 4 if has_completed else None,
            "sampling": {
                "top_k": 20,
                "top_p": 0.8,
                "temperature": 0.7,
            },
            "trial_isolation": "process",
            "model_load": "per_trial",
        },
        "measurement_availability": {
            "timing": {
                "status": "available" if has_completed else "unavailable",
                "detail": "std::chrono::steady_clock" if has_completed else "no completed trial",
            },
            "process_memory": {
                "status": (
                    "available"
                    if (has_completed and first_peak_rss is not None)
                    else "unavailable"
                ),
                "detail": "/proc/self/status" if has_completed else "no completed trial",
            },
            "gpu_memory": {
                "status": "unsupported" if has_completed else "unavailable",
                "detail": (
                    "CPU backend does not use GPU memory"
                    if has_completed
                    else "no completed trial"
                ),
            },
        },
        "aggregate": recompute_aggregate(trials),
        "trials": trials,
        "warmup_trials": warmup_trials,
    }


class ValidateResultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = vr.load_json_strict(vr.default_schema_path())
        vr.check_schema_supported(cls.schema)

    def assertValid(self, doc: dict) -> None:
        errors = vr.validate_document(doc, self.schema)
        self.assertEqual(errors, [], f"Expected valid document, got errors: {errors}")

    def assertInvalid(self, doc: dict, expected_substring: str | None = None) -> None:
        errors = vr.validate_document(doc, self.schema)
        self.assertTrue(errors, "Expected validation errors but document passed")
        if expected_substring is not None:
            joined = "\n".join(errors)
            self.assertIn(expected_substring, joined)

    def test_valid_odd_trials(self) -> None:
        self.assertValid(make_valid_document())

    def test_valid_even_trials_median(self) -> None:
        trials = [
            make_completed_trial(0, model_load_ms=10.0, total_ms=100.0),
            make_completed_trial(1, model_load_ms=15.0, total_ms=130.0),
        ]
        doc = make_valid_document(trials=trials, warmup_trials=[])
        self.assertEqual(doc["aggregate"]["metrics"]["model_load_ms"]["median"], 12.5)
        self.assertValid(doc)

    def test_valid_mixed_completed_and_failed(self) -> None:
        trials = [
            make_completed_trial(0, model_load_ms=12.0),
            make_failed_trial(1, kind="process_terminated", exit_code=None, signal=11),
            make_completed_trial(2, model_load_ms=18.0),
        ]
        doc = make_valid_document(trials=trials, warmup_trials=[])
        self.assertValid(doc)

    def test_valid_all_failed_measured_with_completed_warmup(self) -> None:
        trials = [make_failed_trial(0, kind="launch_error", exit_code=None, signal=None)]
        warmups = [make_completed_trial(0)]
        doc = make_valid_document(trials=trials, warmup_trials=warmups)
        self.assertValid(doc)

    def make_v1_2(self, backend: str = "cpu") -> dict:
        doc = make_valid_v1_1_document(
            backend=backend, gpu_layers="all" if backend == "cuda" else None
        )
        doc["schema_version"] = "1.2.0"
        doc["environment"] = make_environment(doc, backend)
        return doc

    def test_environment_required_in_1_2(self) -> None:
        for backend in ("cpu", "cuda"):
            self.assertValid(self.make_v1_2(backend))
        for value in (None, {}):
            doc = self.make_v1_2()
            doc["environment"] = value
            self.assertInvalid(doc, "environment")
        doc = self.make_v1_2()
        del doc["environment"]
        self.assertInvalid(doc, "environment")
        doc = self.make_v1_2()
        del doc["environment"]["host"]["cpu_model"]
        self.assertInvalid(doc, "cpu_model")

    def test_environment_agrees_with_document(self) -> None:
        for backend, section, field, value in (
            ("cpu", "gpu", "name", "Tesla T4"),
            ("cuda", "gpu", "status", "not_applicable"),
            ("cuda", "gpu", "nvml_index", None),
            ("cuda", "gpu", "memory_total_bytes", "16 GB"),
            ("cuda", "build", "cuda_toolkit_version", "not_applicable"),
            ("cpu", "build", "source_revision", "f" * 40),
            ("cpu", "executable", "sha256", None),
            ("cpu", "executable", "status", "unavailable"),
        ):
            with self.subTest(field=field, value=value):
                doc = self.make_v1_2(backend)
                doc["environment"][section][field] = value
                self.assertInvalid(doc, section)

    def test_cpu_layer_counts_not_applicable(self) -> None:
        fields = ("offloaded_layers", "offloadable_layers", "gpu_device")
        doc = self.make_v1_2()
        for field in fields:
            doc["backend"]["execution"][field] = "not_applicable"
            doc["trials"][0]["execution"][field] = "not_applicable"
        self.assertValid(doc)
        for field in fields:
            doc = self.make_v1_2("cuda")
            doc["trials"][0]["execution"][field] = "not_applicable"
            self.assertInvalid(doc, field)

    def test_valid_minor_version_and_unknown_keys_allowed(self) -> None:
        doc = make_valid_v1_1_document()
        doc["schema_version"] = "1.1.1"
        doc["future_root_field"] = {"note": "added in 1.2"}
        doc["hardware"]["numa_nodes"] = 1
        doc["trials"][0]["extra_trial_info"] = True
        doc["aggregate"]["metrics"]["future_metric"] = {
            "count": 0,
            "median": None,
            "min": None,
            "max": None,
        }
        self.assertValid(doc)

    def test_valid_truncated_utf8_with_base64(self) -> None:
        raw = b"hello\xf0\x9f\x98"
        trial = make_completed_trial(
            0,
            generated_tokens=64,
            text=raw.decode("utf-8", errors="replace"),
            text_base64=base64.b64encode(raw).decode("ascii"),
            stop_reason="token_limit",
        )
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertValid(doc)

    def test_valid_zero_and_one_generated_token_nulls(self) -> None:
        trials = [
            make_completed_trial(0, generated_tokens=0, text=""),
            make_completed_trial(1, generated_tokens=1, text="x"),
        ]
        doc = make_valid_document(trials=trials, warmup_trials=[])
        self.assertValid(doc)

    def test_valid_zero_durations_produce_null_rates(self) -> None:
        trial = make_completed_trial(
            0,
            prompt_evaluation_ms=0.0,
            generation_ms=0.0,
            generated_tokens=3,
        )
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertIsNone(trial["metrics"]["prompt_tokens_per_second"])
        self.assertIsNone(trial["metrics"]["generation_tokens_per_second"])
        self.assertValid(doc)

    def test_schema_rejects_unknown_keyword(self) -> None:
        bad_schema = copy.deepcopy(self.schema)
        bad_schema["properties"]["schema_version"]["format"] = "semver"
        with self.assertRaises(vr.SchemaError) as ctx:
            vr.validate_document(make_valid_document(), bad_schema)
        self.assertIn("unsupported schema keyword", str(ctx.exception))

        bad_def = copy.deepcopy(self.schema)
        bad_def["$defs"]["trial"]["dependentRequired"] = {"error": ["status"]}
        with self.assertRaises(vr.SchemaError):
            vr.check_schema_supported(bad_def)

    def test_invalid_schema_version_and_trailing_newline(self) -> None:
        for bad in ("2.0.0", "0.9.0", "1.0", "1.0.0\n"):
            doc = make_valid_document()
            doc["schema_version"] = bad
            self.assertInvalid(doc, "schema_version")

    def test_missing_required_field(self) -> None:
        doc = make_valid_document()
        del doc["hardware"]["usable_cpus"]
        self.assertInvalid(doc, "usable_cpus")

    def test_bool_not_accepted_as_integer(self) -> None:
        doc = make_valid_document()
        doc["configuration"]["repetitions"] = True
        self.assertInvalid(doc, "repetitions")

    def test_completed_failed_exclusivity(self) -> None:
        doc = make_valid_document()
        doc["trials"][0]["error"] = {
            "kind": "inference_error",
            "message": "oops",
            "exit_code": 1,
            "signal": None,
        }
        self.assertInvalid(doc, "oneOf")

        doc2 = make_valid_document(trials=[make_failed_trial(0)], warmup_trials=[])
        doc2["trials"][0]["output"] = {
            "text": "nope",
            "text_base64": None,
            "stop_reason": "end_of_generation",
        }
        self.assertInvalid(doc2, "oneOf")

    def test_filename_with_path_rejected(self) -> None:
        for bad in ("/tmp/model.gguf", "dir/model.gguf", ".."):
            doc = make_valid_document()
            doc["model"]["filename"] = bad
            self.assertInvalid(doc, "filename")

    def test_invalid_aggregate_statistics(self) -> None:
        # Wrong median
        doc = make_valid_document()
        doc["aggregate"]["metrics"]["model_load_ms"]["median"] = 999.0
        self.assertInvalid(doc, "model_load_ms.median")

        # Wrong min
        doc = make_valid_document()
        doc["aggregate"]["metrics"]["model_load_ms"]["min"] = 5.0
        self.assertInvalid(doc, "model_load_ms.min")

        # Wrong max
        doc = make_valid_document()
        doc["aggregate"]["metrics"]["model_load_ms"]["max"] = 25.0
        self.assertInvalid(doc, "model_load_ms.max")

        # Wrong count
        doc = make_valid_document()
        doc["aggregate"]["metrics"]["model_load_ms"]["count"] = 2
        self.assertInvalid(doc, "model_load_ms.count")

        # Zero count with non-null median
        doc = make_valid_document()
        doc["aggregate"]["metrics"]["peak_vram_bytes"]["median"] = 0.0
        self.assertInvalid(doc, "peak_vram_bytes")

    def test_invalid_trial_counts_and_indices(self) -> None:
        doc = make_valid_document()
        doc["configuration"]["repetitions"] = 4
        self.assertInvalid(doc, "repetitions")

        doc = make_valid_document()
        doc["configuration"]["warmup"] = 2
        self.assertInvalid(doc, "warmup")

        doc = make_valid_document()
        doc["aggregate"]["completed_trials"] = 2
        doc["aggregate"]["failed_trials"] = 1
        self.assertInvalid(doc, "completed_trials")

        doc = make_valid_document()
        doc["trials"][1]["index"] = 5
        self.assertInvalid(doc, "sequential index")

        doc = make_valid_document()
        doc["warmup_trials"][0]["index"] = 1
        self.assertInvalid(doc, "warmup_trials[0].index")

    def test_invalid_recomputed_rates(self) -> None:
        doc = make_valid_document()
        doc["trials"][0]["metrics"]["prompt_tokens_per_second"] = 123.0
        self.assertInvalid(doc, "prompt_tokens_per_second")

        # Dividing by generated_tokens instead of (generated_tokens - 1) must fail.
        doc = make_valid_document()
        t0 = doc["trials"][0]["metrics"]
        t0["generation_tokens_per_second"] = t0["generated_tokens"] / (
            t0["generation_ms"] / 1000.0
        )
        self.assertInvalid(doc, "generation_tokens_per_second")

    def test_invalid_null_rules(self) -> None:
        # 0 generated tokens but non-null TTFT
        trial = make_completed_trial(0, generated_tokens=0, text="")
        trial["metrics"]["time_to_first_token_ms"] = 5.0
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertInvalid(doc, "time_to_first_token_ms")

        # 1 generated token but non-null generation_ms
        trial = make_completed_trial(0, generated_tokens=1, text="a")
        trial["metrics"]["generation_ms"] = 10.0
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertInvalid(doc, "generation_ms")

        # >= 2 generated tokens but null generation_ms
        trial = make_completed_trial(0, generated_tokens=2, text="ab")
        trial["metrics"]["generation_ms"] = None
        trial["metrics"]["generation_tokens_per_second"] = None
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertInvalid(doc, "generation_ms")

        # Zero prompt_evaluation_ms but non-null prompt rate
        trial = make_completed_trial(0, prompt_evaluation_ms=0.0)
        trial["metrics"]["prompt_tokens_per_second"] = 0.0
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertInvalid(doc, "prompt_tokens_per_second")

    def test_invalid_text_base64_cases(self) -> None:
        # Base64 present when output is valid UTF-8
        trial = make_completed_trial(
            0,
            text="hello",
            text_base64=base64.b64encode(b"hello").decode("ascii"),
        )
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertInvalid(doc, "must be null when output bytes are valid UTF-8")

        # Base64 decodes to invalid UTF-8, but text does not match replacement decoding
        raw = b"hi\xe2\x82"
        trial = make_completed_trial(
            0,
            text="wrong",
            text_base64=base64.b64encode(raw).decode("ascii"),
        )
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertInvalid(doc, "does not match U+FFFD-replaced decoding")

        # Bad base64 string
        trial = make_completed_trial(0, text="hi\ufffd", text_base64="not!base64")
        doc = make_valid_document(trials=[trial], warmup_trials=[])
        self.assertInvalid(doc, "text_base64")

    def test_invalid_timestamps_and_config_bounds(self) -> None:
        doc = make_valid_document()
        doc["completed_at"] = "2025-12-31T23:59:59.000Z"
        self.assertInvalid(doc, "precede started_at")

        doc = make_valid_document()
        doc["started_at"] = "2026-02-30T00:00:00.000Z"
        self.assertInvalid(doc, "invalid UTC timestamp")

        doc = make_valid_document()
        doc["configuration"]["context_length"] = 32
        doc["configuration"]["max_tokens"] = 64
        self.assertInvalid(doc, "exceeds context_length")

        doc = make_valid_document()
        doc["trials"][0]["output"]["stop_reason"] = "token_limit"
        self.assertInvalid(doc, "token_limit")

    def test_peak_rss_below_recorded_rss(self) -> None:
        for name in ("rss_before_bytes", "rss_loaded_bytes"):
            doc = make_valid_document()
            memory = doc["trials"][0]["memory"]
            memory[name] = doc["trials"][0]["metrics"]["peak_rss_bytes"] + 1
            self.assertInvalid(doc, f"is below memory.{name}")

    def test_invalid_availability_and_cpu_vram(self) -> None:
        doc = make_valid_document()
        doc["measurement_availability"]["gpu_memory"]["status"] = "unavailable"
        self.assertInvalid(doc, "unsupported")

        doc = make_valid_document()
        doc["trials"][0]["metrics"]["peak_vram_bytes"] = 1024
        doc["aggregate"] = recompute_aggregate(doc["trials"])
        doc["measurement_availability"]["gpu_memory"]["status"] = "available"
        self.assertInvalid(doc, "CPU backend")

        doc = make_valid_document(trials=[make_failed_trial(0)], warmup_trials=[])
        doc["backend"] = {
            "name": "cpu",
            "gpu_offload_supported": False,
            "system_info": "CPU",
        }
        self.assertInvalid(doc, "$.backend")

    def test_cli_exit_codes_and_nan_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_path = tmp_dir / "valid.json"
            valid_path.write_text(json.dumps(make_valid_document()), encoding="utf-8")

            invalid_path = tmp_dir / "invalid.json"
            bad_doc = make_valid_document()
            bad_doc["trials"][0]["metrics"]["total_ms"] = -1.0
            invalid_path.write_text(json.dumps(bad_doc), encoding="utf-8")

            nan_path = tmp_dir / "nan.json"
            nan_path.write_text('{"schema_version": NaN}', encoding="utf-8")

            bad_schema_path = tmp_dir / "bad-schema.json"
            bad_schema = copy.deepcopy(self.schema)
            bad_schema["unknownKeyword"] = True
            bad_schema_path.write_text(json.dumps(bad_schema), encoding="utf-8")

            with mock.patch("sys.stderr", new=io.StringIO()) as err:
                self.assertEqual(vr.main([str(valid_path)]), 0)
                self.assertEqual(err.getvalue(), "")

            with mock.patch("sys.stderr", new=io.StringIO()) as err:
                self.assertEqual(vr.main([str(invalid_path)]), 1)
                self.assertIn("Validation error", err.getvalue())

            with mock.patch("sys.stderr", new=io.StringIO()) as err:
                self.assertEqual(vr.main([str(nan_path)]), 1)
                self.assertIn("NaN", err.getvalue())

            with mock.patch("sys.stderr", new=io.StringIO()) as err:
                self.assertEqual(
                    vr.main([str(valid_path), "--schema", str(bad_schema_path)]), 1
                )
                self.assertIn("Schema error", err.getvalue())

            with mock.patch("sys.stderr", new=io.StringIO()):
                self.assertEqual(vr.main([str(tmp_dir / "missing.json")]), 1)

    def test_valid_v1_1_cpu_and_cuda_documents(self) -> None:
        self.assertValid(make_valid_v1_1_document(backend="cpu"))
        self.assertValid(make_valid_v1_1_document(backend="cuda"))
        self.assertValid(
            make_valid_v1_1_document(
                backend="cuda",
                gpu_layers=20,
                process_attribution="unavailable",
            )
        )

    def test_v1_1_requires_execution_and_gpu_fields(self) -> None:
        doc = make_valid_v1_1_document()
        del doc["configuration"]["execution"]
        self.assertInvalid(doc, "configuration")

        doc = make_valid_v1_1_document()
        del doc["backend"]["execution"]
        self.assertInvalid(doc, "$.backend")

        doc = make_valid_v1_1_document()
        del doc["trials"][0]["execution"]
        self.assertInvalid(doc, "$.trials[0]")

        doc = make_valid_v1_1_document()
        del doc["trials"][0]["memory"]["gpu"]
        self.assertInvalid(doc, "$.trials[0].memory")

        # Failed trial in 1.1.0 must include execution: null.
        doc = make_valid_v1_1_document(include_failed=True)
        self.assertValid(doc)
        del doc["trials"][-1]["execution"]
        self.assertInvalid(doc, "execution")

    def test_v1_1_requested_options_must_match_configuration(self) -> None:
        doc = make_valid_v1_1_document(backend="cuda")
        doc["backend"]["execution"]["requested"]["gpu_layers"] = 16
        self.assertInvalid(doc, "does not match configuration.execution")

        doc = make_valid_v1_1_document(backend="cuda")
        doc["trials"][0]["execution"]["requested"]["flash_attention"] = "disabled"
        self.assertInvalid(doc, "does not match configuration.execution")

    def test_v1_1_cuda_offload_evidence_and_no_silent_cpu_fallback(self) -> None:
        # Silent CPU fallback when CUDA was requested must fail.
        doc = make_valid_v1_1_document(backend="cuda")
        doc["trials"][0]["execution"]["backend"] = "cpu"
        doc["trials"][0]["execution"]["offload"] = "none"
        doc["trials"][0]["execution"]["offloaded_layers"] = 0
        self.assertInvalid(doc, "expected 'cuda'")

        # Missing offload evidence must fail.
        doc = make_valid_v1_1_document(backend="cuda")
        doc["trials"][0]["execution"]["offload_evidence"] = "   "
        self.assertInvalid(doc, "offload_evidence")

        # Zero offloaded layers on CUDA must fail.
        doc = make_valid_v1_1_document(backend="cuda")
        doc["trials"][0]["execution"]["offloaded_layers"] = 0
        doc["trials"][0]["execution"]["offload"] = "none"
        self.assertInvalid(doc, "offloaded_layers")

    def test_v1_1_gpu_memory_cross_checks(self) -> None:
        # peak_vram_bytes must equal memory.gpu.process_peak_sampled_bytes.
        doc = make_valid_v1_1_document(backend="cuda")
        doc["trials"][0]["metrics"]["peak_vram_bytes"] = 999_999
        doc["aggregate"] = recompute_aggregate(doc["trials"])
        self.assertInvalid(doc, "does not equal metrics.peak_vram_bytes")

        # peak_is_sampled must be true.
        doc = make_valid_v1_1_document(backend="cuda")
        doc["trials"][0]["memory"]["gpu"]["peak_is_sampled"] = False
        self.assertInvalid(doc, "peak_is_sampled")

        # process_peak_sampled_bytes must be null when process_attribution is unavailable.
        doc = make_valid_v1_1_document(
            backend="cuda", process_attribution="unavailable"
        )
        doc["trials"][0]["memory"]["gpu"]["process_peak_sampled_bytes"] = 1024
        doc["trials"][0]["metrics"]["peak_vram_bytes"] = 1024
        doc["aggregate"] = recompute_aggregate(doc["trials"])
        doc["measurement_availability"]["gpu_memory"]["status"] = "available"
        self.assertInvalid(doc, "must be null when process_attribution")

        # CPU backend cannot request gpu_layers.
        doc = make_valid_v1_1_document(backend="cpu")
        doc["configuration"]["execution"]["gpu_layers"] = 4
        doc["backend"]["execution"]["requested"]["gpu_layers"] = 4
        for trial in doc["trials"] + doc["warmup_trials"]:
            trial["execution"]["requested"]["gpu_layers"] = 4
        self.assertInvalid(doc, "gpu_layers: must be null when backend is 'cpu'")


def make_execution_options(
    *, backend: str = "cpu", gpu_layers: int | str | None = None
) -> dict:
    if backend == "cuda" and gpu_layers is None:
        gpu_layers = "all"
    return {
        "backend": backend,
        "gpu_layers": gpu_layers if backend == "cuda" else None,
        "main_gpu": 0,
        "flash_attention": "auto",
    }


def make_execution_report(
    requested: dict, *, offloadable_layers: int = 37
) -> dict:
    if requested["backend"] == "cuda":
        offloaded = (
            offloadable_layers
            if requested["gpu_layers"] == "all"
            else min(int(requested["gpu_layers"]), offloadable_layers)
        )
        offload = "full" if offloaded >= offloadable_layers else "partial"
        return {
            "requested": copy.deepcopy(requested),
            "backend": "cuda",
            "cuda_compiled": True,
            "model_layers": offloadable_layers - 1,
            "offloadable_layers": offloadable_layers,
            "offloaded_layers": offloaded,
            "offload": offload,
            "gpu_device": "CUDA0",
            "kv_cache_offloaded": True,
            "flash_attention_resolved": True,
            "kv_cache_type": "f16",
            "offload_evidence": f"llama.cpp load log: offloaded {offloaded}/{offloadable_layers} layers to GPU",
            "devices": [
                {
                    "name": "CUDA0",
                    "description": "Tesla T4",
                    "type": "gpu",
                    "memory_total_bytes": 16_000_000_000,
                    "memory_free_before_load_bytes": 15_000_000_000,
                    "memory_free_after_load_bytes": 9_000_000_000,
                }
            ],
        }
    return {
        "requested": copy.deepcopy(requested),
        "backend": "cpu",
        "cuda_compiled": False,
        "model_layers": None,
        "offloadable_layers": None,
        "offloaded_layers": None,
        "offload": "none",
        "gpu_device": None,
        "kv_cache_offloaded": False,
        "flash_attention_resolved": None,
        "kv_cache_type": "f16",
        "offload_evidence": "CPU backend selected",
        "devices": [],
    }


def make_gpu_memory(
    *,
    backend: str = "cpu",
    process_attribution: str = "available",
    process_peak_bytes: int | None = 6_000_000_000,
) -> dict:
    if backend == "cpu":
        return {
            "status": "unsupported",
            "detail": "CPU backend does not use GPU memory",
            "source": None,
            "sampling": None,
            "samples": None,
            "device_index": None,
            "device_name": None,
            "driver_version": None,
            "device_total_bytes": None,
            "device_free_before_load_bytes": None,
            "device_used_before_load_bytes": None,
            "process_attribution": "unsupported",
            "process_peak_sampled_bytes": None,
            "device_used_peak_sampled_bytes": None,
            "other_processes_before_load": None,
            "other_processes_used_before_load_bytes": None,
            "peak_is_sampled": True,
        }
    actual_process_peak = (
        process_peak_bytes if process_attribution == "available" else None
    )
    return {
        "status": "available",
        "detail": (
            "NVML; sampled peaks are polling lower bounds"
            if process_attribution == "available"
            else "NVML; sampled peaks are polling lower bounds; per-process GPU memory attribution unavailable from driver"
        ),
        "source": "nvml",
        "sampling": "polled every 50 ms",
        "samples": 24,
        "device_index": 0,
        "device_name": "Tesla T4",
        "driver_version": "550.54.15",
        "device_total_bytes": 16_000_000_000,
        "device_free_before_load_bytes": 15_000_000_000,
        "device_used_before_load_bytes": 1_000_000_000,
        "process_attribution": process_attribution,
        "process_peak_sampled_bytes": actual_process_peak,
        "device_used_peak_sampled_bytes": 7_000_000_000,
        "other_processes_before_load": 0,
        "other_processes_used_before_load_bytes": 0,
        "peak_is_sampled": True,
    }


def make_valid_v1_1_document(
    *,
    backend: str = "cpu",
    gpu_layers: int | str | None = None,
    process_attribution: str = "available",
    include_failed: bool = False,
) -> dict:
    exec_opts = make_execution_options(backend=backend, gpu_layers=gpu_layers)
    exec_report = make_execution_report(exec_opts)
    gpu_mem = make_gpu_memory(
        backend=backend,
        process_attribution=process_attribution,
    )
    peak_vram = gpu_mem["process_peak_sampled_bytes"]

    trials: list[dict] = []
    for idx, load_ms in enumerate((10.0, 20.0)):
        trial = make_completed_trial(
            idx, model_load_ms=load_ms, peak_vram_bytes=peak_vram
        )
        trial["memory"]["gpu"] = copy.deepcopy(gpu_mem)
        trial["execution"] = copy.deepcopy(exec_report)
        trials.append(trial)
    if include_failed:
        failed = make_failed_trial(len(trials))
        failed["execution"] = None
        trials.append(failed)

    warmup = make_completed_trial(0, model_load_ms=50.0, peak_vram_bytes=peak_vram)
    warmup["memory"]["gpu"] = copy.deepcopy(gpu_mem)
    warmup["execution"] = copy.deepcopy(exec_report)

    doc = make_valid_document(trials=trials, warmup_trials=[warmup])
    doc["schema_version"] = "1.1.0"
    doc["configuration"]["execution"] = exec_opts
    doc["backend"] = {
        "name": backend,
        "gpu_offload_supported": backend == "cuda",
        "system_info": "CUDA0 : Tesla T4" if backend == "cuda" else "CPU : AVX2 = 1",
        "execution": copy.deepcopy(exec_report),
    }
    if backend == "cuda":
        doc["measurement_availability"]["gpu_memory"] = {
            "status": "available" if peak_vram is not None else "unavailable",
            "detail": gpu_mem["detail"],
        }
    return doc


if __name__ == "__main__":
    unittest.main()
