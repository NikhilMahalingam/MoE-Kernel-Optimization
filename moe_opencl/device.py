"""Minimal NVIDIA OpenCL setup used by the experiments."""

from pathlib import Path

import pyopencl as cl

from moe_opencl.opencl_setup import cache_kernels


KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels"


def find_device():
    """Choose an NVIDIA GPU from an OpenCL platform."""
    for platform in cl.get_platforms():
        for device in platform.get_devices(device_type=cl.device_type.GPU):
            if "NVIDIA" in device.vendor.upper():
                return device
    raise RuntimeError(
        "NVIDIA OpenCL GPU not found. Check the driver and run clinfo."
    )


def create_runtime():
    device = find_device()
    context = cl.Context(devices=[device])
    queue = cl.CommandQueue(
        context, device=device,
        properties=cl.command_queue_properties.PROFILING_ENABLE,
    )
    return context, queue, device


def build_kernel(context, filename):
    source = (KERNEL_DIR / filename).read_text(encoding="utf-8")
    program = cl.Program(context, source).build()
    cache_kernels(program)
    return program
