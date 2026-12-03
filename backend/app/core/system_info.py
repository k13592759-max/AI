"""Real-time hardware and runtime telemetry for JARVIS HUD."""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from typing import Any

import psutil

from app.speech.audio_io import list_audio_devices

_GPU_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def _probe_nvidia_gpu() -> dict[str, Any] | None:
    """Query nvidia-smi at most once every 5 seconds to avoid subprocess overhead."""
    now = time.monotonic()
    if now - _GPU_CACHE["ts"] < 5.0:
        return _GPU_CACHE["data"]

    exe = shutil.which("nvidia-smi")
    if not exe:
        _GPU_CACHE.update({"ts": now, "data": None})
        return None

    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2.0,
        ).strip()
        if not out:
            data = None
        else:
            name, used, total, temp, util = [part.strip() for part in out.splitlines()[0].split(",")]
            data = {
                "name": name,
                "vram_used_mb": int(float(used)),
                "vram_total_mb": int(float(total)),
                "temp_c": int(float(temp)),
                "utilization_percent": int(float(util)),
            }
    except Exception:
        data = None

    _GPU_CACHE.update({"ts": now, "data": data})
    return data


def collect_system_info() -> dict[str, Any]:
    """Collect genuine OS, CPU, RAM, GPU, and audio device metrics."""
    vm = psutil.virtual_memory()
    proc = psutil.Process()
    proc_mem_mb = round(proc.memory_info().rss / (1024 * 1024), 1)
    devices = list_audio_devices()

    return {
        "os": f"{platform.system()} {platform.release()}",
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "cpu_percent": psutil.cpu_percent(interval=None),
        "cpu_cores_logical": psutil.cpu_count(logical=True) or 0,
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "ram_available_gb": round(vm.available / (1024**3), 2),
        "ram_percent": vm.percent,
        "backend_rss_mb": proc_mem_mb,
        "gpu": _probe_nvidia_gpu(),
        "audio_devices": [
            {
                "index": d.index,
                "name": d.name,
                "hostapi": d.hostapi,
                "max_input_channels": d.max_input_channels,
                "max_output_channels": d.max_output_channels,
                "is_default_input": d.is_default_input,
                "is_default_output": d.is_default_output,
            }
            for d in devices
        ],
    }
