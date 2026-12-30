import numpy as np

from . import Tile, load


class Engine:
    def __init__(self, c):
        self.c = c
        self.model = load(c.entrypoint)()
        if c.engine == "onnx":
            import onnxruntime as ort

            self.session = ort.InferenceSession(
                c.weights, providers=["CPUExecutionProvider"]
            )
            (self.key,) = self.session.get_inputs()
            self.names = [x.name for x in self.session.get_outputs()]
        elif c.engine in ("torch", "compile"):
            import torch

            self.net = self.model.load_model(c.weights).eval().to(c.device)
            if c.engine == "compile":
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

                with torch.inference_mode():
                    out = {
                        k: v.detach().cpu().numpy()
                        for k, v in self.net(torch.from_numpy(x).to(c.device)).items()
                    }
        if not out or any(
            len(v) != len(x) or not np.isfinite(v).all() for v in out.values()
        ):
            raise ValueError("invalid outputs")
        return [{k: v[i] for k, v in out.items()} for i in range(len(x))]

    def warm(self):
        c = self.c
        t = Tile(np.zeros((len(c.bands), *c.size), c.dtype), np.ones(c.size, bool))
        x = self.model.preprocess(t)
        for n in {1, c.batch}:
            self.model.postprocess(self.run(np.stack([x] * n))[0], t)
