import json
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from axicon import Config, quality
from axicon.fleet import chart, shard, triton
from axicon.lab import compare
from axicon.observe import capacity
from axicon.rollout import gateway
from axicon.studio import local, visualize


def config():
    return Config(
        name="demo", version="1", entrypoint="algorithm:Net", size=(28, 28), sources={}
    )


def test_shards_and_triton(tmp_path):
    c = config()
    assert "dynamic_batching" in triton(
        c,
        {
            "pixels": {"dims": [1, 28, 28], "dtype": "FP32"},
            "scores": {"dims": [10], "dtype": "FP32"},
        },
        8,
    )
    from axicon import Video

    c.video = Video(streams={str(i): dict(uri="env://CAM") for i in range(5)})
    a = SimpleNamespace(
        output=tmp_path / "chart", shards=2, secret=None, pvc=None, image="demo:v1"
    )
    chart(c, a)
    docs = yaml.safe_load((a.output / "values.yaml").read_text())["objects"]
    assert sum(d["kind"] == "Deployment" for d in docs) == 2
    parts = [set(shard(c.model_copy(deep=True), i, 2).video.streams) for i in range(2)]
    assert not parts[0] & parts[1] and set.union(*parts) == set(c.video.streams)
    c.video.sync_ms = 1
    with pytest.raises(ValueError):
        shard(c, 0, 2)


def test_scan(tmp_path):
    pytest.importorskip("libcst")
    from axicon.research import convert, inventory

    f = tmp_path / "src.py"
    f.write_text(
        "import torch\nimport argparse\nclass Net(torch.nn.Module):\n    def forward(self,x):return x\nraise RuntimeError('training')\n"
    )
    w = tmp_path / "model.pt"
    w.write_bytes(b"empty")
    assert inventory(tmp_path)["models"] == ["src.py:Net"]
    out = tmp_path / "service"
    convert(str(f) + ":Net", w, out, [4, 4], [0], [1])
    s = (out / "algorithm.py").read_text()
    assert "argparse" not in s and "training" not in s
    assert "torch" not in (out / "ort_adapter.py").read_text()
    with pytest.raises(ValueError):
        local(tmp_path, "../x")


def test_debug():
    a = dict(pixel=np.zeros(4), pre=np.ones(5), out=1)
    assert compare([a, dict(a, pre=np.ones(5) * 2, out=0)])["first"] == "pre"
    assert compare([a, a]) == {"first": None}


def test_gallery(tmp_path):
    pytest.importorskip("scipy")
    p = tmp_path / "comparison.npz"
    pred = np.array([[0, 1], [1, 0]])
    np.savez(
        p,
        pixels=np.arange(32, dtype=np.uint8).reshape(2, 1, 4, 4),
        labels=[1, 1],
        research=pred,
        service=pred,
        optimized=pred,
        optimized_shapes=["[]", '[{"xyxy":[0,0,2,2]}]'],
    )
    with np.load(p) as b:
        assert quality.hard_examples(b)[0] == 1
    a, b, c, d, info = visualize(p, 1, 3)
    assert a.size == (12, 12) and d.getbbox() and info["truth"] == 1


def test_metrics():
    pytest.importorskip("torchmetrics")
    assert quality.classification([[1, 2], [2, 0]], [1, 0])["accuracy"] == 1
    assert quality.segmentation([1, 0], [1, 0])["dice"] == 1
    assert quality.retrieval([[0.9, 0.2]], [[1, 0]], 1)["recall_at_k"] == 1
    assert quality.events([[1, 4], [8, 10]], [[0, 4]], 2)["false_alarms_hour"] == 0.5
    r = dict(image="x", polygon=[[0, 0], [2, 0], [2, 2], [0, 2]], score=0.8)
    assert quality.oriented([r, r], [r])["ap"] == 1
    gt = dict(boxes=[[0, 0, 5, 5]], labels=[1])
    assert quality.detection([dict(gt, scores=[0.99])], [gt])["map"] == 1


def test_tracking():
    pytest.importorskip("trackeval")
    scores = quality.tracking(
        dict(
            gt_ids=[[0]],
            tracker_ids=[[0]],
            similarity_scores=[[[1.0]]],
            num_tracker_dets=1,
            num_gt_dets=1,
            num_tracker_ids=1,
            num_gt_ids=1,
            num_timesteps=1,
        )
    )
    assert scores["HOTA"] == scores["IDF1"] == 1


def test_canary():
    pytest.importorskip("sklearn")

    def infer(r):
        body = json.loads(r.content)
        return httpx.Response(
            200,
            json=dict(
                status="ok",
                class_id=int(r.url.host == "candidate"),
                request_id=body["request_id"],
            ),
        )

    proxy = gateway(
        "http://stable",
        "http://candidate",
        percent=100,
        window=2,
        max_disagreement=0.1,
        transport=httpx.MockTransport(infer),
    )
    with TestClient(proxy) as client:

        def go(i):
            return client.post(
                "/v1/predict",
                json=dict(
                    source="x",
                    model_version="1",
                    revision="v1",
                    image_id="img",
                    request_id=str(i),
                    window=dict(x=0, y=0, width=2, height=2),
                ),
            ).json()["class_id"]

        assert [go(i) for i in range(3)] == [1, 0, 0]
        assert client.post("/labels/1?class_id=0").is_success
        s = client.get("/status").json()
        assert s["rollback"] and s["quality"]["accuracy"] == 1
        assert client.post("/labels/missing?class_id=0").status_code == 404


def test_capacity():
    assert (
        capacity([dict(tiles_s=100, p95_ms=12), dict(tiles_s=200, p95_ms=30)], 160, 20)[
            0
        ]["replicas"]
        == 2
    )


def test_cli_inventory(tmp_path, monkeypatch, capsys):
    import sys
    from axicon.cli import main

    monkeypatch.setattr(sys, "argv", ["axicon", "inspect", str(tmp_path)])
    pytest.importorskip("libcst")
    main()
    assert json.loads(capsys.readouterr().out)["models"] == []


def test_shadow_does_not_publish():
    def infer(req):
        payload = json.loads(req.content)
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "class_id": int(req.url.host == "candidate"),
                "request_id": payload["request_id"],
            },
        )

    app = gateway(
        "http://stable",
        "http://candidate",
        shadow=100,
        transport=httpx.MockTransport(infer),
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/predict",
            json={
                "source": "x",
                "model_version": "1",
                "revision": "r",
                "image_id": "a",
                "request_id": "m",
                "window": {"x": 0, "y": 0, "width": 1, "height": 1},
            },
        )
        assert response.json()["class_id"] == 0
        assert client.get("/status").json()["quality"]["disagreement"] == 1


def test_studio(tmp_path):
    pytest.importorskip("gradio")
    from axicon.studio import build

    app = build(tmp_path)
    assert {"scan", "extract", "evaluate"} <= {
        d["api_name"] for d in app.config["dependencies"]
    }


def test_matrix(monkeypatch):
    from axicon.hardware import matrix
    from axicon.engine import Engine

    monkeypatch.setattr(Engine, "__init__", lambda self, c: None)
    monkeypatch.setattr(Engine, "warm", lambda self: None)
    c = config()
    c.engine = "torch"
    rows = matrix(c)
    assert {r["target"] for r in rows} == {"cpu", "V100", "L4", "A100", "H100"}
    assert all(
        r["state"].startswith("excluded")
        for r in rows
        if r["target"] == "V100"
        and (r["precision"] == "bf16" or r["engine"] == "compile")
    )
