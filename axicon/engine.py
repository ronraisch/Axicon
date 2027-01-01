import numpy as np

from . import Tile, load
from .observe import span
from .hardware import gpu_info, threads


class Engine:
    def __init__(self, c):
        self.c = c
        self.remote = None
        if c.vision:
            from .vlm import Remote

            self.remote = Remote(c)
            if c.engine in ("vllm", "openai"):
                self.model = self.remote
                return
        if c.native:
            from .native import NativeModel

            self.model = NativeModel(c)
            return
        self.model = load(c.entrypoint)()
        if c.precision != "fp32" and (
            c.engine not in ("torch", "compile") or c.device != "cuda"
        ):
            raise ValueError("AMP requires CUDA torch")
        if c.engine == "onnx":
            import onnxruntime as ort

            ort.disable_telemetry_events()

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads(c)
            self.session = ort.InferenceSession(
                c.weights, sess_options=options, providers=["CPUExecutionProvider"]
            )
            (self.key,) = self.session.get_inputs()
            self.names = [x.name for x in self.session.get_outputs()]
        elif c.engine in ("torch", "compile"):
            import torch

            if c.device == "cuda":
                gpu_info(c)
            else:
                torch.set_num_threads(threads(c))
            self.net = self.model.load_model(c.weights).eval().to(c.device)
            from .aituning import attach

            if not attach(self, c) and c.engine == "compile":
                self.net = torch.compile(self.net)
        elif c.engine == "triton":
            import os

            from tritonclient.grpc import InferenceServerClient

            self.client = InferenceServerClient(os.environ["TRITON_URL"])
            self.names = [
                o.name
                for o in self.client.get_model_metadata(c.name, c.version).outputs
            ]

    def run(self, x):
        c = self.c
        if c.engine in ("vllm", "openai"):
            self.remote.client.metrics = getattr(self, "stage", None)
            return list(self.remote.client.pool.map(self.remote.infer, x))
        if c.native:
            return self.model.infer(x)
        match c.engine:
            case "python":
                out = self.model.predict_batch(x)
            case "onnx":
                out = dict(
                    zip(
                        self.names,
                        self.session.run(None, {self.key.name: x}),
                        strict=True,
                    )
                )
            case "triton":
                from tritonclient.grpc import InferInput
                from tritonclient.utils import np_to_triton_dtype

                inp = InferInput("pixels", x.shape, np_to_triton_dtype(x.dtype))
                inp.set_data_from_numpy(x)
                res = self.client.infer(
                    c.name, [inp], model_version=c.version, client_timeout=c.timeout
                )
                out = {k: res.as_numpy(k) for k in self.names}
            case _:
                import torch

                from contextlib import nullcontext

                amp = (
                    nullcontext()
                    if c.precision == "fp32"
                    else torch.autocast(
                        "cuda",
                        dtype=torch.float16
                        if c.precision == "fp16"
                        else torch.bfloat16,
                    )
                )
                with torch.inference_mode(), amp:
                    import os

                    timed = (
                        c.device == "cuda" and os.getenv("AXICON_CUDA_TIMING") == "1"
                    )
                    if timed:
                        points = [
                            torch.cuda.Event(enable_timing=True) for _ in range(4)
                        ]
                        points[0].record()
                    with span("transfer.input"):
                        tensor = (x if torch.is_tensor(x) else torch.from_numpy(x)).to(
                            c.device
                        )
                    if timed:
                        points[1].record()
                    with span("model.forward"):
                        output = self.net(tensor)
                    if timed:
                        points[2].record()
                    with span("transfer.output"):
                        out = {
                            k: (
                                v.float()
                                if v.dtype in (torch.float16, torch.bfloat16)
                                else v
                            )
                            .detach()
                            .cpu()
                            .numpy()
                            for k, v in output.items()
                        }
                    if timed:
                        points[3].record()
                        points[3].synchronize()
                        if hasattr(self, "stage"):
                            for i, k in enumerate(["input", "forward", "output"]):
                                self.stage.labels("cuda_" + k).observe(
                                    points[i].elapsed_time(points[i + 1]) / 1000
                                )
        if not out or any(
            len(v) != len(x) or not np.isfinite(v).all() for v in out.values()
        ):
            raise ValueError("invalid outputs")
        return [{k: v[i] for k, v in out.items()} for i in range(len(x))]

    def close(self):
        if self.remote:
            self.remote.client.close()

    def warm(self):
        if self.remote:
            self.remote.client.metrics = getattr(self, "stage", None)
        if self.c.engine in ("vllm", "openai"):
            return
        from .aituning import end_warmup

        try:
            return self._warm()
        finally:
            end_warmup()

    def _warm(self):
        c = self.c
        if c.native:
            return self.model.warm()
        t = Tile(np.zeros((len(c.bands), *c.size), c.dtype), np.ones(c.size, bool))
        x = self.model.preprocess(t)
        for n in {1, c.batch}:
            self.model.postprocess(self.run(np.stack([x] * n))[0], t)
