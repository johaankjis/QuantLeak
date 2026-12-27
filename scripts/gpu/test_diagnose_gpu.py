#!/usr/bin/env python3
"""Unit tests for scripts/gpu/diagnose_gpu.py (live missing-tools + mocked probes)."""

from __future__ import annotations

from contextlib import redirect_stdout
import ctypes
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))

import diagnose_gpu


class _FakeNvmlLib:
    """In-memory test double for libnvidia-ml.so.1 ctypes symbols."""

    def __init__(self, *, init_rc: int = 0) -> None:
        self.init_rc = init_rc
        self.shutdown_called = False

    def nvmlInit_v2(self) -> int:
        return self.init_rc

    def nvmlShutdown(self) -> int:
        self.shutdown_called = True
        return 0

    def nvmlSystemGetDriverVersion(self, buf: Any, length: Any) -> int:
        buf.value = b"550.54.15"
        return 0

    def nvmlSystemGetCudaDriverVersion_v2(self, out_ptr: Any) -> int:
        out_ptr._obj.value = 12040
        return 0

    def nvmlDeviceGetCount_v2(self, out_ptr: Any) -> int:
        out_ptr._obj.value = 1
        return 0

    def nvmlDeviceGetHandleByIndex_v2(self, idx: Any, out_ptr: Any) -> int:
        out_ptr._obj.value = 0x1000 + idx.value
        return 0

    def nvmlDeviceGetName(self, handle: Any, buf: Any, length: Any) -> int:
        buf.value = b"Tesla T4"
        return 0

    def nvmlDeviceGetUUID(self, handle: Any, buf: Any, length: Any) -> int:
        buf.value = b"GPU-11112222-3333-4444-5555-666677778888"
        return 0

    def nvmlDeviceGetMemoryInfo(self, handle: Any, mem_ptr: Any) -> int:
        mem_ptr._obj.total = 16106127360
        mem_ptr._obj.free = 15000000000
        mem_ptr._obj.used = 1106127360
        return 0

    def nvmlDeviceGetCudaComputeCapability(self, handle: Any, maj: Any, min_: Any) -> int:
        maj._obj.value = 7
        min_._obj.value = 5
        return 0


class _FakeCudartLib:
    def cudaRuntimeGetVersion(self, out_ptr: Any) -> int:
        out_ptr._obj.value = 12020
        return 0

    def cudaDriverGetVersion(self, out_ptr: Any) -> int:
        out_ptr._obj.value = 12040
        return 0

    def cudaGetDeviceCount(self, out_ptr: Any) -> int:
        out_ptr._obj.value = 1
        return 0


class TestDiagnoseGpu(unittest.TestCase):
    def test_tolerant_when_everything_missing(self) -> None:
        with (
            mock.patch.object(diagnose_gpu.shutil, "which", return_value=None),
            mock.patch.object(
                diagnose_gpu.ctypes, "CDLL", side_effect=OSError("library not found")
            ) as cdll,
            tempfile.TemporaryDirectory() as tmp,
        ):
            out_file = Path(tmp) / "diag.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = diagnose_gpu.main(["--output", str(out_file)])
            self.assertEqual(code, 0)
            # Every library lookup went through the patch, so none reached this host's.
            self.assertEqual(
                [call.args[0] for call in cdll.call_args_list],
                [*diagnose_gpu._NVML_LIBRARIES, *diagnose_gpu._CUDART_LIBRARIES],
            )
            report = json.loads(buf.getvalue())
            saved = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(report, saved)
            self.assertEqual(report["schema_version"], 1)
            self.assertFalse(report["nvidia_smi"]["available"])
            self.assertFalse(report["nvml"]["available"])
            self.assertFalse(report["nvcc"]["available"])
            self.assertFalse(report["cuda_runtime"]["available"])
            self.assertFalse(report["summary"]["gpu_detected"])
            self.assertEqual(report["summary"]["device_count"], 0)
            self.assertEqual(report["summary"]["devices"], [])

    def test_gpu_host_libraries_reach_report(self) -> None:
        """The same patch point yields a GPU-present report on a host without a GPU."""

        def load(name: str) -> object:
            return _FakeNvmlLib() if "nvidia-ml" in name else _FakeCudartLib()

        with (
            mock.patch.object(diagnose_gpu.shutil, "which", return_value=None),
            mock.patch.object(diagnose_gpu.ctypes, "CDLL", side_effect=load),
        ):
            report = diagnose_gpu.collect_diagnostics()
        self.assertTrue(report["nvml"]["available"])
        self.assertTrue(report["cuda_runtime"]["available"])
        self.assertTrue(report["summary"]["gpu_detected"])
        self.assertEqual(report["summary"]["device_count"], 1)
        self.assertEqual(report["summary"]["driver_version"], "550.54.15")
        self.assertEqual(report["summary"]["cuda_driver_version"], "12.4")
        self.assertEqual(report["summary"]["cuda_runtime_version"], "12.2")

    def test_probes_bind_no_callable_defaults(self) -> None:
        """A callable default is fixed at definition time and ignores later patching."""
        probes = [f for n, f in inspect.getmembers(diagnose_gpu, inspect.isfunction)
                  if n.startswith("probe_")]
        self.assertEqual(len(probes), 4)
        for probe in probes:
            for parameter in inspect.signature(probe).parameters.values():
                if parameter.default is not inspect.Parameter.empty:
                    self.assertFalse(callable(parameter.default), f"{probe.__name__}: {parameter}")

    def test_mocked_nvidia_smi_and_nvcc_parsing(self) -> None:
        csv_output = (
            "0, NVIDIA L4, GPU-abcd, 535.104.05, 23034, 1024, 22010, 8.9\n"
        )
        header_output = (
            "| NVIDIA-SMI 535.104.05   Driver Version: 535.104.05   CUDA Version: 12.2 |\n"
        )
        nvcc_output = (
            "nvcc: NVIDIA (R) Cuda compiler driver\n"
            "Cuda compilation tools, release 12.2, V12.2.140\n"
        )

        def fake_run(argv: list[str], timeout: float = 10.0) -> tuple[int, str, str]:
            if argv[0].endswith("nvidia-smi"):
                if len(argv) > 1:
                    return 0, csv_output, ""
                return 0, header_output, ""
            if argv[0].endswith("nvcc"):
                return 0, nvcc_output, ""
            return 1, "", "unexpected"

        with (
            mock.patch.object(
                diagnose_gpu.shutil,
                "which",
                side_effect=lambda name: f"/usr/bin/{name}",
            ),
            mock.patch.object(diagnose_gpu, "_run_command", side_effect=fake_run),
        ):
            smi = diagnose_gpu.probe_nvidia_smi()
            self.assertTrue(smi["available"])
            self.assertEqual(smi["driver_version"], "535.104.05")
            self.assertEqual(smi["cuda_driver_version"], "12.2")
            self.assertEqual(len(smi["gpus"]), 1)
            gpu = smi["gpus"][0]
            self.assertEqual(gpu["name"], "NVIDIA L4")
            self.assertEqual(gpu["compute_capability"], "8.9")
            self.assertEqual(gpu["memory_total_mib"], 23034)
            self.assertEqual(gpu["memory_total_bytes"], 23034 * 1024 * 1024)

            nvcc = diagnose_gpu.probe_nvcc()
            self.assertTrue(nvcc["available"])
            self.assertEqual(nvcc["toolkit_version"], "12.2")
            self.assertEqual(nvcc["full_version"], "V12.2.140")

    def test_mocked_nvml_and_cuda_runtime(self) -> None:
        fake_nvml = _FakeNvmlLib()
        nvml = diagnose_gpu.probe_nvml(cdll_loader=lambda _name: fake_nvml)
        self.assertTrue(nvml["available"])
        self.assertTrue(fake_nvml.shutdown_called)
        self.assertEqual(nvml["driver_version"], "550.54.15")
        self.assertEqual(nvml["cuda_driver_version"], "12.4")
        self.assertEqual(nvml["device_count"], 1)
        self.assertEqual(nvml["devices"][0]["name"], "Tesla T4")
        self.assertEqual(nvml["devices"][0]["compute_capability"], "7.5")
        self.assertEqual(nvml["devices"][0]["memory_total_bytes"], 16106127360)

        # Init failure is handled gracefully.
        bad_nvml = _FakeNvmlLib(init_rc=6)
        nvml_err = diagnose_gpu.probe_nvml(cdll_loader=lambda _name: bad_nvml)
        self.assertFalse(nvml_err["available"])
        self.assertIn("error code 6", nvml_err["detail"])

        cudart = diagnose_gpu.probe_cuda_runtime(cdll_loader=lambda _name: _FakeCudartLib())
        self.assertTrue(cudart["available"])
        self.assertEqual(cudart["runtime_version"], "12.2")
        self.assertEqual(cudart["driver_version"], "12.4")
        self.assertEqual(cudart["device_count"], 1)

    def test_live_invocation_on_this_host_emits_valid_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = diagnose_gpu.main(["--compact"])
        self.assertEqual(code, 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["schema_version"], 1)
        self.assertIn("summary", report)
        self.assertIn("host", report)


if __name__ == "__main__":
    unittest.main()
