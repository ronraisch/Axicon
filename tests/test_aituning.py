import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axicon import Config
from axicon.aitune_ci import compare, faster
from axicon.aituning import attach, boundary, eligible
from axicon.organization import pipeline


def config():
    return Config(
        name="demo",
        version="1",
        entrypoint="algorithm:Model",
        engine="torch",
        size=[8, 8],
        sources={},
        device="cuda",
        gpu="L4",
    )


@pytest.mark.parametrize("gpu", ["L4", "A100", "H100", "V100", "auto"])
def test_ci_target(gpu):
    c = config()
    c.gpu = gpu
    plan = {
        "config": c.model_dump(mode="json"),
        "product": "gpu",
        "sla": {"minRate": 3, "p95": 150},
    }
    for stage in ["integration", "production"]:
        script = pipeline({stage: plan})["compare-" + stage]["script"]
        assert ("axicon.aitune_ci" in script[-2]) == (gpu not in ("auto", "V100"))
        assert "podman push" in script[-1]
    c.device = "cpu"
    assert not eligible(c.model_dump())
    c.device = "cuda"
    c.engine = "triton"
    assert not eligible(c.model_dump())


def test_native_boundaries():
    torch = pytest.importorskip("torch")
    leaf = torch.nn.Linear(3, 2)
    owner = SimpleNamespace(
        net=SimpleNamespace(model=SimpleNamespace(model=leaf, image_encoder=leaf))
    )
    for protocol in ("prompt", "predict", "vision"):
        parent, attr = boundary(
            owner, SimpleNamespace(native=SimpleNamespace(protocol=protocol))
        )
        assert getattr(parent, attr) is (owner.net if protocol == "vision" else leaf)


def test_tamper(tmp_path, monkeypatch):
    c = config()
    c.device = "cpu"
    pytest.importorskip("torch")
    from axicon.aituning import fingerprint

    (tmp_path / "manifest.json").write_text(
        json.dumps(dict(target=fingerprint(c), sha256="wrong"))
    )
    (tmp_path / "model.ait").write_bytes(b"x")
    monkeypatch.setenv("AXICON_AITUNE_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="mismatch"):
        attach(SimpleNamespace(net=None), c)


def test_repeated_gain():
    base = dict(passed=True, suite_sha256="a", service_per_s=100)
    assert not faster([base] * 3, [base, base, dict(base, service_per_s=900)])
    assert faster([base] * 3, [dict(base, service_per_s=104)] * 3)
    with pytest.raises(ValueError):
        faster([base] * 3, [dict(base, suite_sha256="b")] * 3)


@pytest.mark.parametrize(
    "mode", ["fast", "slow", "rejected", "missing", "identical", "broken"]
)
def test_runner(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)
    Path("component").mkdir()
    Path("component/axicon.yaml").write_text(
        yaml.safe_dump(config().model_dump(mode="json"))
    )
    monkeypatch.setenv("AXICON_INTEGRATION_SUITE", str(tmp_path))
    Path("suite.json").write_text("[]")
    if mode != "missing":
        Path("tuning").mkdir()
        Path("tuning/suite.json").write_text(
            "[]" if mode == "identical" else '[{"request":{"image_id":"other"}}]'
        )
    commands = []

    def run(cmd, **kw):
        commands.append(cmd)
        if cmd[1] != "run":
            return
        assert "none" in cmd and "nvidia.com/gpu=all" in cmd
        if "aitune" in cmd:
            assert not any(":/fixtures" in x for x in cmd)
            out = Path(next(x for x in cmd if ":/out:" in x).split(":")[0])
            (out / "manifest.json").write_text("{}")
            return
        d = (
            Path(next(x for x in cmd if ":/reports:" in x).split(":")[0])
            / "integration"
        )
        d.mkdir(exist_ok=True)
        candidate = "test-candidate" in cmd
        if mode == "broken" or (candidate and mode == "rejected"):
            raise subprocess.CalledProcessError(1, cmd)
        (d / "comparison.json").write_text(
            json.dumps(
                dict(
                    passed=True,
                    service_per_s=150 if candidate and mode == "fast" else 100,
                    suite_sha256=__import__("hashlib").sha256(b"[]").hexdigest(),
                )
            )
        )

    monkeypatch.setattr(subprocess, "run", run)
    if mode == "broken":
        with pytest.raises(subprocess.CalledProcessError):
            compare("integration", "test", 1, 10)
        return
    compare("integration", "test", 1, 10)
    info = json.loads(Path("reports/integration/aitune.json").read_text())
    assert info["passed"]
    assert (info["selected"] == "aitune") == (mode == "fast")
    assert any(c[1] == "tag" for c in commands) == (mode == "fast")


def test_real_cpu_roundtrip(tmp_path):
    pytest.importorskip("aitune.torch")
    import torch
    from axicon.starter import init
    import rasterio

    root = tmp_path / "service"
    init(root, "torch")
    request = json.loads((root / "request.json").read_text())
    request["source"] = "local"
    with rasterio.open(root / "data/v1/test.tif") as src:
        mean = torch.tensor(src.read().astype("float32")).mean().item()
    cases = [dict(request=request, expected={"mean": mean}, ms=12)]
    (root / "data/suite.json").write_text(json.dumps(cases))
    subprocess.run(
        ["axicon", "aitune", "data", "--output", "artifact"], cwd=root, check=True
    )
    subprocess.run(
        ["axicon", "certify", "data", "--stage", "integration"],
        cwd=root,
        check=True,
        env=dict(os.environ, AXICON_AITUNE_DIR=str(root / "artifact")),
    )
    assert (
        json.loads((root / "reports/integration/comparison.json").read_text())[
            "matched"
        ]
        == 1
    )


@pytest.mark.parametrize(
    "loss,passing",
    [(0.004, True), (0.005, True), (0.006, False), (float("nan"), False)],
)
def test_labeled_gate(tmp_path, monkeypatch, loss, passing):
    from axicon import certify, service
    from fastapi import FastAPI
    import axicon

    app = FastAPI()

    @app.post("/v1/predict")
    def predict():
        return {"score": 0.8 - loss} if loss == loss else {"score": 0.7}

    monkeypatch.setattr(service, "create_app", lambda c: app)

    def metric(rows, labels):
        assert list(labels) == [1]
        return {"quality": rows[0]["score"] if loss == loss else loss}

    monkeypatch.setattr(axicon, "load", lambda path: metric)
    c = config()
    c.max_drop = 0.005
    c.quality_metric = "metrics:evaluate"
    cases = [dict(request={}, expected=dict(score=0.8), label=1)]
    report = {}
    if passing:
        certify.replay(c, tmp_path, cases, quality=report)
        assert report["metrics"]["quality"]["drop"] == pytest.approx(loss)
    else:
        with pytest.raises(ValueError):
            certify.replay(c, tmp_path, cases, quality=report)
    del cases[0]["label"]
    with pytest.raises(ValueError):
        certify.replay(c, tmp_path, cases, quality={})


def test_split(tmp_path):
    from axicon.aitune_ci import check_split

    other = tmp_path / "other"
    other.mkdir()
    for root in (tmp_path, other):
        (root / "suite.json").write_text(
            json.dumps([dict(request=dict(image_id="same"), expected=root.name)])
        )
        (root / "video.mp4").write_bytes(b"same")
    for video in (True, False):
        with pytest.raises(ValueError):
            check_split(tmp_path, other, video)
