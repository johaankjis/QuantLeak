#!/usr/bin/env python3
"""GPU and CUDA environment diagnostic tool for QuantLeak.

Stdlib-only script that probes nvidia-smi, NVML (libnvidia-ml.so.1 via ctypes),
nvcc, and the CUDA runtime library (libcudart via ctypes) and emits a structured
JSON report. Tolerant of any or all GPU/CUDA components being absent.
"""

from __future__ import annotations

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_SUBPROCESS_TIMEOUT = 10.0

_NVML_LIBRARIES = ("libnvidia-ml.so.1", "libnvidia-ml.so")
_CUDART_LIBRARIES = (
    "libcudart.so",
    "libcudart.so.12",
    "libcudart.so.11.0",
    "/usr/local/cuda/lib64/libcudart.so",
)

_CUDA_VERSION_HEADER_RE = re.compile(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)*)")
_NVCC_RELEASE_RE = re.compile(r"release\s+([0-9]+(?:\.[0-9]+)*)(?:,\s*(V[0-9.]+))?")


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


def _format_cuda_int_version(raw: int) -> str | None:
    if raw <= 0:
        return None
    major = raw // 1000
    minor = (raw % 1000) // 10
    return f"{major}.{minor}"


def _parse_int_or_none(value: str) -> int | None:
    text = value.strip()
    if not text or text.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]"}:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None


def _clean_str_or_none(value: str) -> str | None:
    text = value.strip()
    if not text or text.upper() in {"[N/A]", "N/A", "[NOT SUPPORTED]"}:
        return None
    return text


def _run_command(argv: list[str], timeout: float = DEFAULT_SUBPROCESS_TIMEOUT) -> tuple[int, str, str]:
    completed = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return completed.returncode, completed.stdout, completed.stderr


def probe_nvidia_smi(executable: str = "nvidia-smi") -> dict[str, Any]:
    """Query GPU devices and driver info via nvidia-smi."""
    resolved = shutil.which(executable)
    if resolved is None:
        return {
            "available": False,
            "path": None,
            "driver_version": None,
            "cuda_driver_version": None,
            "gpus": [],
            "detail": f"{executable} not found on PATH",
        }

    query_fields = (
        "index,name,uuid,driver_version,memory.total,memory.used,memory.free,compute_cap"
    )
    try:
        rc, stdout, stderr = _run_command(
            [resolved, f"--query-gpu={query_fields}", "--format=csv,noheader,nounits"]
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "path": resolved,
            "driver_version": None,
            "cuda_driver_version": None,
            "gpus": [],
            "detail": f"failed to invoke nvidia-smi: {exc}",
        }

    if rc != 0:
        msg = (stderr or stdout).strip() or f"exit status {rc}"
        return {
            "available": False,
            "path": resolved,
            "driver_version": None,
            "cuda_driver_version": None,
            "gpus": [],
            "detail": f"nvidia-smi failed: {msg}",
        }

    gpus: list[dict[str, Any]] = []
    driver_version: str | None = None
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 8:
            continue
        idx = _parse_int_or_none(parts[0])
        name = _clean_str_or_none(parts[1])
        uuid = _clean_str_or_none(parts[2])
        drv = _clean_str_or_none(parts[3])
        if drv and driver_version is None:
            driver_version = drv
        mem_total_mib = _parse_int_or_none(parts[4])
        mem_used_mib = _parse_int_or_none(parts[5])
        mem_free_mib = _parse_int_or_none(parts[6])
        compute_cap = _clean_str_or_none(parts[7])
        gpus.append(
            {
                "index": idx,
                "name": name,
                "uuid": uuid,
                "driver_version": drv,
                "compute_capability": compute_cap,
                "memory_total_mib": mem_total_mib,
                "memory_used_mib": mem_used_mib,
                "memory_free_mib": mem_free_mib,
                "memory_total_bytes": mem_total_mib * 1024 * 1024 if mem_total_mib is not None else None,
                "memory_used_bytes": mem_used_mib * 1024 * 1024 if mem_used_mib is not None else None,
                "memory_free_bytes": mem_free_mib * 1024 * 1024 if mem_free_mib is not None else None,
            }
        )

    cuda_driver_version: str | None = None
    try:
        h_rc, h_out, _ = _run_command([resolved])
        if h_rc == 0:
            m = _CUDA_VERSION_HEADER_RE.search(h_out)
            if m:
                cuda_driver_version = m.group(1)
    except (OSError, subprocess.SubprocessError):
        pass

    return {
        "available": True,
        "path": resolved,
        "driver_version": driver_version,
        "cuda_driver_version": cuda_driver_version,
        "gpus": gpus,
        "detail": None if gpus else "nvidia-smi succeeded but reported 0 GPUs",
    }


def probe_nvml(
    library_names: tuple[str, ...] = _NVML_LIBRARIES,
    cdll_loader: Any = None,
) -> dict[str, Any]:
    """Query NVML directly via ctypes without requiring NVIDIA headers or packages."""
    # Resolved per call: a default of ctypes.CDLL would be bound at definition time
    # and ignore any later replacement of ctypes.CDLL.
    if cdll_loader is None:
        cdll_loader = ctypes.CDLL
    lib = None
    loaded_name: str | None = None
    last_error: str | None = None
    for name in library_names:
        try:
            lib = cdll_loader(name)
            loaded_name = name
            break
        except OSError as exc:
            last_error = str(exc)

    if lib is None:
        return {
            "available": False,
            "library": None,
            "driver_version": None,
            "cuda_driver_version": None,
            "device_count": 0,
            "devices": [],
            "detail": f"NVML library not loadable ({last_error or 'not found'})",
        }

    init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit", None)
    shutdown_fn = getattr(lib, "nvmlShutdown", None)
    if init_fn is None or shutdown_fn is None:
        return {
            "available": False,
            "library": loaded_name,
            "driver_version": None,
            "cuda_driver_version": None,
            "device_count": 0,
            "devices": [],
            "detail": "NVML library missing nvmlInit_v2/nvmlShutdown symbols",
        }

    if hasattr(init_fn, "restype"):
        init_fn.restype = ctypes.c_int
    if hasattr(shutdown_fn, "restype"):
        shutdown_fn.restype = ctypes.c_int
    rc = init_fn()
    if rc != 0:
        return {
            "available": False,
            "library": loaded_name,
            "driver_version": None,
            "cuda_driver_version": None,
            "device_count": 0,
            "devices": [],
            "detail": f"nvmlInit_v2 returned error code {rc}",
        }

    driver_version: str | None = None
    cuda_driver_version: str | None = None
    devices: list[dict[str, Any]] = []
    device_count = 0

    try:
        drv_fn = getattr(lib, "nvmlSystemGetDriverVersion", None)
        if drv_fn is not None:
            buf = ctypes.create_string_buffer(128)
            if drv_fn(buf, ctypes.c_uint(len(buf))) == 0:
                driver_version = buf.value.decode("utf-8", errors="replace") or None

        cuda_drv_fn = getattr(lib, "nvmlSystemGetCudaDriverVersion_v2", None) or getattr(
            lib, "nvmlSystemGetCudaDriverVersion", None
        )
        if cuda_drv_fn is not None:
            raw_ver = ctypes.c_int(0)
            if cuda_drv_fn(ctypes.byref(raw_ver)) == 0:
                cuda_driver_version = _format_cuda_int_version(raw_ver.value)

        count_fn = getattr(lib, "nvmlDeviceGetCount_v2", None) or getattr(
            lib, "nvmlDeviceGetCount", None
        )
        handle_fn = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(
            lib, "nvmlDeviceGetHandleByIndex", None
        )
        name_fn = getattr(lib, "nvmlDeviceGetName", None)
        uuid_fn = getattr(lib, "nvmlDeviceGetUUID", None)
        mem_fn = getattr(lib, "nvmlDeviceGetMemoryInfo", None)
        cc_fn = getattr(lib, "nvmlDeviceGetCudaComputeCapability", None)

        if count_fn is not None and handle_fn is not None:
            c_count = ctypes.c_uint(0)
            if count_fn(ctypes.byref(c_count)) == 0:
                device_count = int(c_count.value)
                for idx in range(device_count):
                    handle = ctypes.c_void_p()
                    if handle_fn(ctypes.c_uint(idx), ctypes.byref(handle)) != 0:
                        continue
                    dev: dict[str, Any] = {
                        "index": idx,
                        "name": None,
                        "uuid": None,
                        "compute_capability": None,
                        "memory_total_bytes": None,
                        "memory_free_bytes": None,
                        "memory_used_bytes": None,
                    }
                    if name_fn is not None:
                        nbuf = ctypes.create_string_buffer(128)
                        if name_fn(handle, nbuf, ctypes.c_uint(len(nbuf))) == 0:
                            dev["name"] = nbuf.value.decode("utf-8", errors="replace") or None
                    if uuid_fn is not None:
                        ubuf = ctypes.create_string_buffer(128)
                        if uuid_fn(handle, ubuf, ctypes.c_uint(len(ubuf))) == 0:
                            dev["uuid"] = ubuf.value.decode("utf-8", errors="replace") or None
                    if mem_fn is not None:
                        mem = _NvmlMemory()
                        if mem_fn(handle, ctypes.byref(mem)) == 0:
                            dev["memory_total_bytes"] = int(mem.total)
                            dev["memory_free_bytes"] = int(mem.free)
                            dev["memory_used_bytes"] = int(mem.used)
                    if cc_fn is not None:
                        major = ctypes.c_int(0)
                        minor = ctypes.c_int(0)
                        if cc_fn(handle, ctypes.byref(major), ctypes.byref(minor)) == 0:
                            dev["compute_capability"] = f"{major.value}.{minor.value}"
                    devices.append(dev)
    finally:
        try:
            shutdown_fn()
        except Exception:
            pass

    return {
        "available": True,
        "library": loaded_name,
        "driver_version": driver_version,
        "cuda_driver_version": cuda_driver_version,
        "device_count": device_count,
        "devices": devices,
        "detail": None if devices else "NVML initialized with 0 devices",
    }


def probe_nvcc(executable: str = "nvcc") -> dict[str, Any]:
    """Check for the CUDA compiler (nvcc) and parse toolkit version."""
    resolved = shutil.which(executable)
    if resolved is None:
        return {
            "available": False,
            "path": None,
            "toolkit_version": None,
            "full_version": None,
            "detail": f"{executable} not found on PATH",
        }
    try:
        rc, stdout, stderr = _run_command([resolved, "--version"])
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "available": False,
            "path": resolved,
            "toolkit_version": None,
            "full_version": None,
            "detail": f"failed to invoke nvcc: {exc}",
        }
    if rc != 0:
        msg = (stderr or stdout).strip() or f"exit status {rc}"
        return {
            "available": False,
            "path": resolved,
            "toolkit_version": None,
            "full_version": None,
            "detail": f"nvcc --version failed: {msg}",
        }

    toolkit_version: str | None = None
    full_version: str | None = None
    match = _NVCC_RELEASE_RE.search(stdout)
    if match:
        toolkit_version = match.group(1)
        full_version = match.group(2)

    return {
        "available": True,
        "path": resolved,
        "toolkit_version": toolkit_version,
        "full_version": full_version,
        "detail": None,
    }


def probe_cuda_runtime(
    library_names: tuple[str, ...] = _CUDART_LIBRARIES,
    cdll_loader: Any = None,
) -> dict[str, Any]:
    """Probe CUDA runtime/driver versions via libcudart if present."""
    # Resolved per call: a default of ctypes.CDLL would be bound at definition time
    # and ignore any later replacement of ctypes.CDLL.
    if cdll_loader is None:
        cdll_loader = ctypes.CDLL
    lib = None
    loaded_name: str | None = None
    last_error: str | None = None
    for name in library_names:
        try:
            lib = cdll_loader(name)
            loaded_name = name
            break
        except OSError as exc:
            last_error = str(exc)

    if lib is None:
        return {
            "available": False,
            "library": None,
            "runtime_version": None,
            "driver_version": None,
            "device_count": None,
            "detail": f"CUDA runtime library not loadable ({last_error or 'not found'})",
        }

    runtime_version: str | None = None
    driver_version: str | None = None
    device_count: int | None = None

    rt_fn = getattr(lib, "cudaRuntimeGetVersion", None)
    if rt_fn is not None:
        val = ctypes.c_int(0)
        if rt_fn(ctypes.byref(val)) == 0:
            runtime_version = _format_cuda_int_version(val.value)

    drv_fn = getattr(lib, "cudaDriverGetVersion", None)
    if drv_fn is not None:
        val = ctypes.c_int(0)
        if drv_fn(ctypes.byref(val)) == 0:
            driver_version = _format_cuda_int_version(val.value)

    cnt_fn = getattr(lib, "cudaGetDeviceCount", None)
    if cnt_fn is not None:
        val = ctypes.c_int(0)
        if cnt_fn(ctypes.byref(val)) == 0:
            device_count = int(val.value)

    return {
        "available": True,
        "library": loaded_name,
        "runtime_version": runtime_version,
        "driver_version": driver_version,
        "device_count": device_count,
        "detail": None,
    }


def collect_diagnostics() -> dict[str, Any]:
    """Run all GPU/CUDA probes and return a consolidated JSON-serializable dict."""
    nvidia_smi = probe_nvidia_smi()
    nvml = probe_nvml()
    nvcc = probe_nvcc()
    cuda_runtime = probe_cuda_runtime()

    if nvml["available"] and nvml["devices"]:
        summary_devices = nvml["devices"]
    elif nvidia_smi["available"] and nvidia_smi["gpus"]:
        summary_devices = [
            {
                "index": g["index"],
                "name": g["name"],
                "uuid": g["uuid"],
                "compute_capability": g["compute_capability"],
                "memory_total_bytes": g["memory_total_bytes"],
                "memory_free_bytes": g["memory_free_bytes"],
                "memory_used_bytes": g["memory_used_bytes"],
            }
            for g in nvidia_smi["gpus"]
        ]
    else:
        summary_devices = []

    driver_version = nvml["driver_version"] or nvidia_smi["driver_version"]
    cuda_driver_version = (
        nvml["cuda_driver_version"]
        or nvidia_smi["cuda_driver_version"]
        or cuda_runtime["driver_version"]
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "nvidia_smi": nvidia_smi,
        "nvml": nvml,
        "nvcc": nvcc,
        "cuda_runtime": cuda_runtime,
        "summary": {
            "gpu_detected": len(summary_devices) > 0,
            "nvml_available": bool(nvml["available"]),
            "nvidia_smi_available": bool(nvidia_smi["available"]),
            "cuda_toolkit_available": bool(nvcc["available"]),
            "cuda_runtime_available": bool(cuda_runtime["available"]),
            "driver_version": driver_version,
            "cuda_driver_version": cuda_driver_version,
            "cuda_runtime_version": cuda_runtime["runtime_version"],
            "cuda_toolkit_version": nvcc["toolkit_version"],
            "device_count": len(summary_devices),
            "devices": summary_devices,
        },
    }


def _write_json_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Emit a JSON diagnostic report of GPU, driver, NVML, nvcc, and CUDA runtime availability."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to save the JSON report atomically (in addition to stdout).",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Emit single-line compact JSON instead of pretty-printed JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = collect_diagnostics()
    text = json.dumps(report, indent=None if args.compact else 2) + "\n"
    if args.output is not None:
        try:
            _write_json_atomic(args.output, text)
        except OSError as exc:
            print(f"error: unable to write '{args.output}': {exc}", file=sys.stderr)
            return 1
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
