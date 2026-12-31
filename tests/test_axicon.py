import asyncio
import json
import runpy
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from axicon import Config, Request
from axicon.deploy import render
from axicon.optimize import gate, optimize
from axicon.service import Runtime, create_app

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def setup(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    root = ROOT / "example"
    monkeypatch.syspath_prepend(str(root))
    runpy.run_path(str(root / "demo.py"))
    return Config(**yaml.safe_load((root / "axicon.yaml").read_text())), json.loads(
        (root / "request.json").read_text()
    )


def test_http(setup):
    c, r = setup
    with TestClient(create_app(c)) as client:
        assert client.get("/ready").status_code == 200
        assert client.post("/v1/predict", json=r).json()["mean"] == 59.5
        assert "axicon_stage_seconds_count" in client.get("/metrics").text
        for update in [
            dict(image_id="../foo"),
            dict(model_version="0"),
            dict(source="private"),
        ]:
            assert client.post("/v1/predict", json=r | update).status_code == 422


def test_batch(setup):
    c, r = setup

    async def run():
        rt = Runtime(c)
        async with rt.lifespan(None):
            results = await asyncio.gather(
                *(
                    rt.predict(
                        Request(**(r | dict(window=r["window"] | dict(x=i)))), "http"
                    )
                    for i in range(4)
                )
            )
            assert [v["mean"] for v in results] == [59.5, 60.5, 61.5, 62.5]

    asyncio.run(run())


@pytest.mark.parametrize("fail", [True, False])
def test_confirm(setup, fail):
    c, r = setup
    c.amqp = ("in", "out")
    rt = Runtime(c)
    rt.channel = Mock()
    rt.predict = AsyncMock(return_value={})
    msg = AsyncMock()
    msg.body = json.dumps(r).encode()

    async def publish(*a, **kw):
        msg.ack.assert_not_awaited()
        assert kw["mandatory"]
        if fail:
            raise RuntimeError()

    rt.channel.default_exchange.publish = publish
    if fail:
        with pytest.raises(RuntimeError):
            asyncio.run(rt.consume(msg))
        msg.ack.assert_not_awaited()
        msg.nack.assert_awaited_once()
    else:
        asyncio.run(rt.consume(msg))
        msg.ack.assert_awaited_once()


def test_deploy(setup):
    c, _ = setup
    dep, svc, sm, cm, rule = yaml.safe_load_all(render(c, "image"))
    assert (
        dep["spec"]["selector"]["matchLabels"]
        == svc["spec"]["selector"]
        == sm["spec"]["selector"]["matchLabels"]
    )
    panels = json.loads(cm["data"]["brightness.json"])["panels"]
    assert any("by pod" in p["title"] for p in panels)
    assert all('pod=~"$pod"' in p["targets"][0]["expr"] for p in panels)
    variables = json.loads(cm["data"]["brightness.json"])["templating"]["list"]
    assert variables[-1]["name"] == "pod" and variables[-1]["includeAll"]
    assert {f"Stage P{q} (seconds)" for q in (50, 95, 99)} <= {
        p["title"] for p in panels
    }
    assert rule["kind"] == "PrometheusRule"


def test_gate():
    m = Mock()
    m.evaluate.side_effect = [{"small": 0.91}, {"small": 0.90}]
    with pytest.raises(ValueError):
        gate(m, [], [], [], 0.005)


def test_onnx(setup):
    import onnx
    from onnx import helper as h

    c, _ = setup
    graph = h.make_graph(
        [h.make_node("ReduceMean", ["pixels"], ["mean"], axes=[1, 2, 3], keepdims=0)],
        "test",
        [h.make_tensor_value_info("pixels", 1, [None, 1, 8, 8])],
        [h.make_tensor_value_info("mean", 1, [None])],
    )
    onnx.save(
        h.make_model(graph, ir_version=9, opset_imports=[h.make_opsetid("", 17)]),
        "test.onnx",
    )
    c.engine = "onnx"
    c.weights = "test.onnx"
    for i in range(2):
        np.savez(f"{i}.npz", pixels=np.full((5, 1, 8, 8), i, dtype="uint16"))
    assert optimize(c, "0.npz", "1.npz", "release").batch in [1, 2, 4]
    assert Path("release/holdout.json").exists()


def test_scaffold(tmp_path, monkeypatch):
    import subprocess

    monkeypatch.chdir(tmp_path)
    subprocess.run(["axicon", "init", "service"], check=True)
    monkeypatch.chdir("service")
    for args in (
        ["validate"],
        ["benchmark", "-n", "8"],
        ["optimize", "tune.npz", "holdout.npz"],
        ["--config", "release/axicon.yaml", "package"],
    ):
        subprocess.run(["axicon", *args], check=True)
    assert not Path("image/data").exists()
    assert Path("image/manifest.json").exists()
    assert Path(".agents/skills/research-to-axicon/SKILL.md").exists()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_torch(tmp_path, monkeypatch, device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA hardware required")
    import subprocess

    monkeypatch.chdir(tmp_path)
    subprocess.run(
        ["axicon", "init", "net", "--backend", "torch" if device == "cpu" else "cuda"],
        check=True,
    )
    run = subprocess.run(
        ["axicon", "benchmark", "-n", "8"],
        cwd="net",
        capture_output=True,
        text=True,
        check=True,
    )
    assert abs(json.loads(run.stdout)["sample"]["mean"] - 32827.5) < 0.05


def test_remote(setup):
    import httpx
    from axicon.pixels import Pixels

    c, r = setup
    c.sources = {"nfs": "https://pixels.example/read"}

    async def read():
        p = Pixels(c)
        await p.client.aclose()

        def handler(req):
            return httpx.Response(200, headers={"X-Revision": "v1"}, content=bytes(128))

        p.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        try:
            assert (await p.read(Request(**r))).pixels.shape == (1, 8, 8)
            with pytest.raises(ValueError):
                await p.read(Request(**(r | {"revision": "bad"})))
        finally:
            await p.close()

    asyncio.run(read())


def test_edges(setup):
    from axicon.pixels import Pixels

    c, r = setup

    async def run():
        p = Pixels(c)
        req = Request(**r)
        req.window.x = 14
        try:
            for _ in range(3):
                t = await p.read(req)
                assert t.valid.sum() == 16
        finally:
            await p.close()

    asyncio.run(run())


def test_rabbit_live(setup, monkeypatch):
    import os
    import aio_pika as aq

    url = os.getenv("AXICON_TEST_RABBIT")
    if not url:
        pytest.skip("set AXICON_TEST_RABBIT for broker integration")
    c, r = setup
    monkeypatch.setenv("AMQP_URL", url)

    async def run():
        async with await aq.connect(url) as conn:
            ch = await conn.channel()
            source = await ch.declare_queue(auto_delete=True)
            output = await ch.declare_queue(auto_delete=True)
            c.amqp = (source.name, output.name)
            rt = Runtime(c)
            async with rt.lifespan(None):
                await ch.default_exchange.publish(
                    aq.Message(json.dumps(r).encode()), source.name
                )
                async with asyncio.timeout(15):
                    async with output.iterator() as stream:
                        async for msg in stream:
                            assert json.loads(msg.body)["mean"] == 59.5
                            await msg.ack()
                            break

    asyncio.run(run())


def test_plugin(setup, monkeypatch):
    from axicon import pixels, Tile

    c, r = setup
    c.sources = {"nfs": "plugin:test"}

    class Plugin:
        def __init__(self, config, client):
            self.c = config

        async def read(self, r):
            return Tile(
                np.ones((1, *self.c.size), dtype=self.c.dtype),
                np.ones(self.c.size, bool),
            )

    ep = Mock()
    ep.load.return_value = Plugin
    monkeypatch.setattr(pixels, "entry_points", lambda **kw: [ep])
    with TestClient(create_app(c)) as client:
        assert client.post("/v1/predict", json=r).json()["mean"] == 1


def test_triton_protocol(setup, monkeypatch):
    import sys
    from axicon.engine import Engine

    c, r = setup
    c.engine = "triton"
    grpc = Mock()
    client = grpc.InferenceServerClient.return_value
    output = Mock()
    output.name = "mean"
    client.get_model_metadata.return_value.outputs = [output]
    client.infer.return_value.as_numpy.return_value = np.array([1.0])
    monkeypatch.setitem(sys.modules, "tritonclient.grpc", grpc)
    monkeypatch.setitem(sys.modules, "tritonclient.utils", Mock())
    monkeypatch.setenv("TRITON_URL", "localhost:8001")
    assert Engine(c).run(np.ones((1, 1, 8, 8), np.float32))[0]["mean"] == 1


def test_dashboard_incident(setup, monkeypatch):
    monkeypatch.delenv("AXICON_STAGE", raising=False)
    c, request = setup
    with TestClient(create_app(c)) as client:

        def snapshot():
            return client.get("/dashboard/status").json()

        assert snapshot()["diagnosis"]["state"] == "Idle"
        assert client.post("/v1/predict", json=request).is_success
        assert snapshot()["diagnosis"]["successful"] == 1
        body = request | {"model_version": "wrong", "request_id": "test-incident"}
        assert client.post("/v1/predict", json=body).status_code == 422
        result = snapshot()
        assert result["diagnosis"]["state"] == "Degraded"
        assert result["diagnosis"]["failures"] == 1
        event = result["recent"][-1]
        assert (event["id"], event["code"], event["failed"]) == (
            "test-incident",
            422,
            "Validation",
        )
        assert "image_id" not in event and "source" not in event
        assert "Queue + inference" in result["recent"][0]["spans"]


def test_dashboard_window():
    from axicon.dashboard import diagnose

    rows = [{"time": 90000, "failed": None, "ms": i} for i in range(1, 21)]
    rows.append({"time": 1, "failed": "Image streamer", "ms": 999})
    assert diagnose(True, rows, {}, 19, 100000)["state"] == "Healthy"
    assert diagnose(True, rows, {}, 18, 100000)["state"] == "Slow"
    assert diagnose(False, rows, {}, 18, 100000)["state"] == "Unavailable"
    streams = {"cam1": {"stale": True, "p95_ms": 4}}
    assert diagnose(True, [], streams, 10, 100000, True)["state"] == "Degraded"
