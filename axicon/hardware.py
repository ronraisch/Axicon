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


def matrix(c):
    """Report real warmups on attached hardware and policy-only rows elsewhere."""
    from importlib.util import find_spec
    from .engine import Engine

    rows = []
    gpu = None
    if find_spec("torch"):
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name()
    for name, cc in {"cpu": None, **CAPABILITIES}.items():
        local = cc is None or bool(gpu and re.search(r"\b" + name + r"\b", gpu, re.I))
        if c.engine in {"torch", "compile"}:
            options = [("torch", "fp32"), ("compile", "fp32")]
            if cc:
                options.extend([("torch", "fp16"), ("torch", "bf16")])
        else:
            options = [(c.engine, c.precision)]
        for engine, precision in options:
            row = {"target": name, "engine": engine, "precision": precision}
            rows.append(row)
            if engine == "triton":
                row["state"] = "remote target requires server metadata"
                continue
            if cc and (
                engine not in ("torch", "compile")
                or (cc < (8, 0) and (engine == "compile" or precision == "bf16"))
            ):
                row["state"] = "excluded by runtime policy"
                continue
            if not local:
                row["state"] = "unmeasured"
                continue
            candidate = c.model_copy(
                update={
                    "engine": engine,
                    "precision": precision,
                    "device": "cuda" if cc else "cpu",
                    "gpu": name if cc else "auto",
                }
            )
            try:
                Engine(candidate).warm()
            except Exception as exc:
                row.update(state="failed", reason=type(exc).__name__)
            else:
                row.update(state="warmup passed", hardware=gpu if cc else "cpu")
    return rows
