"""Host and accelerator resource snapshot for the control plane."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional

import psutil
import torch


def device_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU (Host)"


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def allocation_options() -> Dict[str, Any]:
    """What a job may be given on this machine, with sensible defaults."""
    cuda = torch.cuda.is_available()
    cpus = psutil.cpu_count() or 1
    vram_total = 0.0
    if cuda:
        vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    return {
        "devices": ["auto", "cpu"] + (["cuda"] if cuda else []),
        "cuda_available": cuda,
        "device_name": device_name(),
        "cpu_count": cpus,
        "vram_total_mb": round(vram_total, 1),
        "defaults": {
            "device": "auto",
            "cpu_threads": max(1, cpus // 2),
            "gpu_memory_fraction": 0.8 if cuda else None,
            "mixed_precision": cuda,
            "batch_size": 16,
        },
    }


def resolve_allocation(
    device: str = "auto",
    cpu_threads: Optional[int] = None,
    gpu_memory_fraction: Optional[float] = None,
    mixed_precision: Optional[bool] = None,
) -> Dict[str, Any]:
    """Validate a request for resources and turn it into concrete settings.

    Asking for a GPU that is not there is an error, never a silent fallback to CPU.
    """
    requested = (device or "auto").lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("Device must be auto, cpu, or cuda.")
    cuda = torch.cuda.is_available()
    if requested == "cuda" and not cuda:
        raise ValueError("This computer has no CUDA GPU available. Choose cpu or auto.")
    resolved = "cuda" if (requested == "cuda" or (requested == "auto" and cuda)) else "cpu"

    cpus = psutil.cpu_count() or 1
    if cpu_threads is not None and not 1 <= cpu_threads <= cpus:
        raise ValueError(f"CPU threads must be between 1 and {cpus}.")
    if gpu_memory_fraction is not None:
        if resolved != "cuda":
            gpu_memory_fraction = None
        elif not 0.1 <= gpu_memory_fraction <= 1.0:
            raise ValueError("GPU memory share must be between 0.1 and 1.0.")
    use_amp = bool(mixed_precision) if mixed_precision is not None else (resolved == "cuda")
    if use_amp and resolved != "cuda":
        use_amp = False
    return {
        "device": resolved,
        "requested_device": requested,
        "cpu_threads": cpu_threads,
        "gpu_memory_fraction": gpu_memory_fraction,
        "mixed_precision": use_amp,
    }


@contextmanager
def applied_allocation(allocation: Dict[str, Any]) -> Iterator[None]:
    """Apply thread and GPU-memory limits for one job, then put them back."""
    previous_threads = torch.get_num_threads()
    if allocation.get("cpu_threads"):
        torch.set_num_threads(int(allocation["cpu_threads"]))
    if allocation.get("device") == "cuda" and allocation.get("gpu_memory_fraction"):
        torch.cuda.set_per_process_memory_fraction(float(allocation["gpu_memory_fraction"]), 0)
    try:
        yield
    finally:
        torch.set_num_threads(previous_threads)
        if allocation.get("device") == "cuda" and allocation.get("gpu_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(1.0, 0)


def get_resource_snapshot() -> Dict[str, Any]:
    cuda = torch.cuda.is_available()
    total_vram = 0.0
    used_vram = 0.0
    reserved_vram = 0.0
    if cuda:
        props = torch.cuda.get_device_properties(0)
        total_vram = props.total_memory / (1024 * 1024)
        used_vram = torch.cuda.memory_allocated(0) / (1024 * 1024)
        reserved_vram = torch.cuda.memory_reserved(0) / (1024 * 1024)

    ram = psutil.virtual_memory()
    disk_root = "C:\\" if os.name == "nt" else "/"
    disk = psutil.disk_usage(disk_root)
    return {
        "status": "HEALTHY",
        "pytorch_version": torch.__version__,
        "cuda_available": cuda,
        "device_name": device_name(),
        "device": get_device(),
        "vram_total_mb": round(total_vram, 1),
        "vram_used_mb": round(used_vram, 1),
        "vram_reserved_mb": round(reserved_vram, 1),
        "vram_free_mb": round(max(0.0, total_vram - reserved_vram), 1),
        "ram_total_gb": round(ram.total / (1024**3), 1),
        "ram_used_gb": round(ram.used / (1024**3), 1),
        "ram_percent": ram.percent,
        "cpu_usage_percent": psutil.cpu_percent(interval=0.1),
        "cpu_count": psutil.cpu_count() or 1,
        "disk_free_gb": round(disk.free / (1024**3), 1),
        "disk_total_gb": round(disk.total / (1024**3), 1),
    }
