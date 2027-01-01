"""Offline NVIDIA AITune compilation and verified deployment of one inference boundary."""

import json
import os
import tempfile
from collections import deque
from pathlib import Path

from .research import digest

# Active only inside the single-purpose calibration process. FastAPI executes
# the forward pass on a worker thread, so a context variable would miss it.
_capture = None


def end_warmup():
    if _capture is not None:
        _capture.samples.clear()


def eligible(config):
    return (
        config["device"] == "cuda"
        and config["gpu"] in {"L4", "A100", "H100"}
        and (config.get("native") or config["engine"] in {"torch", "compile"})
        and not (config.get("video") or {}).get("fast_model")
    )


def boundary(owner, c):
    if not c.native or c.native.protocol == "vision":
        return owner, "net"
    if c.native.protocol == "prompt":
        return owner.net.model, "image_encoder"
    # Predict-style wrappers may hold the Torch module one or two levels down.
    import torch

    for _ in range(3):
        name = "net" if hasattr(owner, "net") else "model"
        child = getattr(owner, name, None)
        if isinstance(child, torch.nn.Module):
            return owner, name
        owner = child
    raise ValueError("No Torch inference boundary")


def fingerprint(c):
    import torch
    from .hardware import gpu_info

    return dict(
        component=c.name,
        version=c.version,
        gpu=c.gpu,
        device=torch.cuda.get_device_name() if c.device == "cuda" else "cpu",
        capability=list(gpu_info(c)) if c.device == "cuda" else [],
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        weights=digest(c.weights) if c.weights else None,
        batch=c.batch,
        size=list(c.size),
        precision=c.precision,
        entrypoint=c.entrypoint,
        max_drop=c.max_drop,
    )


class Capture:
    def __init__(self):
        self.samples = deque(maxlen=16)
        self.module = None
        self.handle = None

    def record(self, module, args, kwargs):
        import torch

        if (
            kwargs
            or not args
            or not all(
                torch.is_tensor(x) and x.ndim and len(x) == len(args[0]) for x in args
            )
        ):
            raise ValueError("AITune needs positional batched tensors")
        for i in range(min(16, len(args[0]))):
            self.samples.append(tuple(x[i].detach().to("cpu", copy=True) for x in args))


def attach(owner, c):
    """Called once during service construction, before warmup."""
    artifact = os.getenv("AXICON_AITUNE_DIR")
    if not artifact and _capture is None:
        return False
    parent, name = boundary(owner, c)
    module = getattr(parent, name)
    if _capture is not None:
        if _capture.module is not None:
            raise ValueError("Multiple inference boundaries")
        _capture.module = module
        _capture.handle = module.register_forward_pre_hook(
            _capture.record, with_kwargs=True
        )
    else:
        path = Path(artifact)
        meta = json.loads((path / "manifest.json").read_text())
        if (
            meta["target"] != fingerprint(c)
            or digest(path / "model.ait") != meta["sha256"]
        ):
            raise ValueError("AITune artifact or hardware mismatch")
        import aitune.torch as ait

        # OpenShift runs the service with a read-only application directory.
        work = tempfile.TemporaryDirectory(prefix="axicon-ait-")
        owner._artifact_workspace = work
        (Path(work.name) / "model.ait").symlink_to((path / "model.ait").resolve())
        restored = ait.load(
            module, "model.ait", storage=ait.LocalTorchStorage(work.name)
        )
        setattr(parent, name, restored)
    return True


def compile_module(c, module, samples, directory):
    import torch
    import aitune.torch as ait
    from aitune.torch import backend

    if not samples or module is None:
        raise ValueError("No calibration inputs")
    if c.device == "cpu":
        # Explicit smoke test only. CPU never enters the CI promotion path.
        strategy = ait.FirstWinsStrategy([backend.TorchEagerBackend()])
        strategy.enable_performance_validation(False)
    else:
        backends = [
            backend.TensorRTBackend(backend.TensorRTBackendConfig(enable_tf32=False)),
            backend.TorchInductorAotBackend(),
        ]
        if c.max_drop > 0:
            backends.append(
                backend.TensorRTBackend(
                    backend.TensorRTBackendConfig(
                        enable_tf32=False,
                        quantization_config=backend.ONNXAutoCastConfig(
                            precision="fp16"
                        ),
                    )
                )
            )
        strategy = ait.MinLatencyStrategy(backends)
    tuned = ait.Module(module, "axicon", strategy=strategy)
    batches = sorted({1, c.batch})
    # A tensor passed directly to AITune is ONE sample, including all its axes.
    data = [tuple(x.to(c.device) for x in sample) for sample in samples]
    with torch.no_grad():
        ait.tune(
            tuned,
            data,
            batch_sizes=batches,
            device=c.device,
            max_num_batches_per_batch_size=8,
            ignore_failing_modules=False,
        )
        for n in batches:
            args = [torch.stack([x] * n) for x in data[-1]]
            tuned(*args)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    storage = ait.LocalTorchStorage(directory, remove_checkpoint_after_tune=True)
    ait.save(tuned, "model.ait", storage=storage)
    meta = dict(
        target=fingerprint(c),
        sha256=digest(directory / "model.ait"),
        batch_sizes=batches,
        examples=len(data),
        max_drop=c.max_drop,
    )
    (directory / "manifest.json").write_text(json.dumps(meta, indent=2))
    return meta


def tune(c, suite, output):
    from .certify import replay

    global _capture
    root = Path(suite).resolve()
    cases = json.loads((root / "suite.json").read_text())
    if (
        not cases
        or any(not case.get("expected") for case in cases)
        or os.getenv("AXICON_AITUNE_DIR")
    ):
        raise ValueError("Require a clean baseline and independent tuning examples")
    capture = Capture()
    _capture = capture
    try:
        replay(c.model_copy(deep=True), root, cases)
    finally:
        _capture = None
        if capture.handle is not None:
            capture.handle.remove()
    return compile_module(c, capture.module, capture.samples, output)
