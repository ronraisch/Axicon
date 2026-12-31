import pytest
from axicon import Config
from axicon.hardware import check_gpu, threads


@pytest.mark.parametrize(
    "gpu,cc", [("V100", (7, 0)), ("L4", (8, 9)), ("A100", (8, 0)), ("H100", (9, 0))]
)
def test_gpu(gpu, cc):
    c = Config(
        name="test",
        entrypoint="a:b",
        sources={},
        version="1",
        size=[1, 1],
        gpu=gpu,
        engine="torch",
        device="cuda",
    )
    for precision in ["fp32", "fp16", "bf16"]:
        c.precision = precision
        if gpu == "V100" and precision == "bf16":
            with pytest.raises(ValueError):
                check_gpu(c, gpu, cc, ["sm_70"])
        else:
            assert check_gpu(c, "NVIDIA " + gpu, cc, ["sm_70"]) == cc
    with pytest.raises(ValueError):
        check_gpu(c, "wrong GPU", cc, [])
    if gpu == "V100":
        c.precision = "fp32"
        with pytest.raises(ValueError):
            check_gpu(c, gpu, cc, [])


def test_threads():
    c = Config(
        name="test",
        entrypoint="a:b",
        sources={},
        version="1",
        size=[1, 1],
        resources={"cpu": "500m"},
    )
    assert threads(c) == 1


def test_export_regression(tmp_path, monkeypatch):
    import json
    import numpy as np
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("onnx")
    from axicon import VisionModel
    from axicon.optimize import optimize

    class Net(torch.nn.Module):
        def forward(self, x):
            return {"v": x + 1}

    class Model(VisionModel):
        def load_model(self, weights):
            return Net()

    monkeypatch.setattr(sys.modules[__name__], "ExportModel", Model, raising=False)
    monkeypatch.setattr(torch, "compile", lambda model: model)
    c = Config(
        name="test",
        entrypoint=__name__ + ":ExportModel",
        sources={},
        version="1",
        size=[2, 2],
        engine="torch",
    )
    for i in [1, 2]:
        np.savez(
            tmp_path / f"{i}.npz", pixels=np.full((2, 1, 2, 2), i, dtype=np.uint16)
        )
    out = tmp_path / "build"
    optimize(c, tmp_path / "1.npz", tmp_path / "2.npz", out)
    assert any(
        row["engine"] == "onnx" and "error" not in row
        for row in json.loads((out / "trials.json").read_text())
    )


def test_real_gpu(monkeypatch):
    """Execute a convolution and compare against CUDA FP32 on a matching runner."""
    import os
    import numpy as np
    import sys
    from axicon.engine import Engine
    from axicon import VisionModel

    gpu = os.getenv("AXICON_TEST_GPU")
    if not gpu:
        pytest.skip("set AXICON_TEST_GPU to a physical target name")
    import torch

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 8, 3, padding=1, bias=False)
            torch.nn.init.constant_(self.conv.weight, 1 / 32)

        def forward(self, x):
            return {"features": self.conv(x)}

    class Model(VisionModel):
        def load_model(self, weights):
            return Network()

    monkeypatch.setattr(sys.modules[__name__], "GpuModel", Model, raising=False)
    c = Config(
        name="gpu",
        entrypoint=__name__ + ":GpuModel",
        version="1",
        device="cuda",
        engine="torch",
        gpu=gpu,
        sources={},
        size=[64, 64],
        bands=[1, 2, 3],
    )
    x = np.random.default_rng(12).random((2, 3, 64, 64), dtype=np.float32)
    expected = Engine(c).run(x)
    for prec in ["fp16"] if gpu == "V100" else ["fp16", "bf16"]:
        actual = Engine(c.model_copy(update={"precision": prec})).run(x)
        for a, b in zip(expected, actual, strict=True):
            np.testing.assert_allclose(
                a["features"], b["features"], atol=0.005, rtol=0.01
            )
