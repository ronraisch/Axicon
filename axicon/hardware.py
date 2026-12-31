"""Hardware policy only. Execution stays in PyTorch and ONNX Runtime."""

import os
import re

CAPABILITIES = {"V100": (7, 0), "L4": (8, 9), "A100": (8, 0), "H100": (9, 0)}


def check_gpu(c, name, cc, archs):
    if c.gpu != "auto":
        if CAPABILITIES[c.gpu] != cc or not re.search(
            r"\b" + c.gpu + r"\b", name, re.I
        ):
            raise ValueError(f"Expected {c.gpu}, received {name} SM {cc}")
    if cc == (7, 0) and "sm_70" not in archs:
        raise ValueError("V100 requires a PyTorch build with sm_70")
    if cc < (8, 0) and (c.precision == "bf16" or c.engine == "compile"):
        raise ValueError("Use eager FP32 or FP16 on Volta")
    return cc


def gpu_info(c):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return check_gpu(
        c,
        torch.cuda.get_device_name(),
        torch.cuda.get_device_capability(),
        torch.cuda.get_arch_list(),
    )


def threads(c):
    if c.cpu_threads:
        return c.cpu_threads
    cpu = c.resources.get("cpu", "1")
    quota = float(cpu[:-1]) / 1000 if cpu.endswith("m") else float(cpu)
    return max(
        1,
        min(
            int(quota),
            len(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else os.cpu_count() or 1,
        ),
    )
