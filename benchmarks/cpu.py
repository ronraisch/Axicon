"""Time a small convolution stack with CPU thread and batch sweeps."""

import time
import numpy as np
import torch
from axicon import Config, VisionModel
from axicon.engine import Engine


class Conv(torch.nn.Sequential):
    def forward(self, x):
        return {"outputs": super().forward(x)}


class Model(VisionModel):
    def load_model(self, weights):
        torch.manual_seed(5)
        nn = torch.nn
        return Conv(
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )


if __name__ == "__main__":
    x = np.random.default_rng(5).random((8, 3, 256, 256), dtype="float32")
    ref = None
    for threads in (1, 2, 4):
        c = Config(
            name="cpu",
            entrypoint="__main__:Model",
            engine="torch",
            version="1",
            size=[256, 256],
            sources={},
            cpu_threads=threads,
            bands=[1, 2, 3],
            batch=8,
        )
        e = Engine(c)
        e.warm()
        for n in (1, 4, 8):
            times = []
            outputs = e.run(x[:n])
            if ref is None:
                ref = e.run(x)
            for i, y in enumerate(outputs):
                np.testing.assert_allclose(
                    ref[i]["outputs"], y["outputs"], rtol=1e-4, atol=1e-6
                )
            for _ in range(5):
                start = time.perf_counter()
                for _ in range(20):
                    e.run(x[:n])
                times.append(time.perf_counter() - start)
            print(threads, n, round(n * 20 / np.median(times), 1), flush=True)
