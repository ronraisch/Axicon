from pathlib import Path
import json
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from axicon import Config, Request
from axicon.intake import entry, notebook
from axicon.organization import read, resolve, contract, manifests, pipeline
from axicon.dashboard import mount
from axicon.certify import certify, match

ROOT = Path(__file__).resolve().parents[1] / "examples"


def cfg():
    return Config(
        name="sam-demo",
        version="1",
        entrypoint="axicon.native:NativeModel",
        sources={"local": "data"},
        size=(256, 384),
        bands=[1, 2, 3],
        dtype="uint8",
        native={
            "task": "segmentation",
            "module": "segment_anything",
            "factory": "sam_model_registry",
            "protocol": "prompt",
            "predictor": "SamPredictor",
            "variant": "vit_b",
        },
    )


def test_choose_cell():
    pytest.importorskip("nbformat")
    p = ROOT / "notebook/exploration.ipynb"
    n = notebook(p)
    assert (
        not n["executed"]
        and n["helpers"] == ["inputs.py", "plots.py"]
        and n["unparsed_cells"] == [1]
    )
    w = "sam_vit_b_01ec64.pth"
    for cell in (None, 5, 10):
        with pytest.raises(ValueError):
            entry(p, w, cell)
    assert entry(p, w, 6)[0] == "segment_anything"
    with pytest.raises(ValueError):
        entry(p, "other.pt", 6)


def test_alias():
    catalog = read(ROOT / "organization/catalog.yaml")
    a = read(ROOT / "organization/answers.yaml")
    a["broker"] = "הראביט של צוות לאבה"
    plans = resolve(cfg(), catalog, a)
    i = contract(plans["integration"])
    assert Request.model_validate(i["example"]).prompt
    assert i["queues"][0] == "test.lava.sam-demo.in"
    assert "rabbit-lava-int" not in json.dumps(i)
    assert contract(plans["production"])["queues"][0] == "prod.lava.sam-demo.in"
    assert "compare-production" in pipeline(plans)
    for mode in ["internal", "enabled"]:
        plan = resolve(cfg(), catalog, dict(a, dashboard=mode))["integration"]
        docs = manifests(plan, "example.invalid/sam:local")
        assert any(x["kind"] == "Route" for x in docs) == (mode == "enabled")
        assert "AXICON_DASH_PASSWORD" in plan["bindings"]
    catalog["pixels"]["scenes"]["production"]["uri"] = "https://user:password@invalid/"
    with pytest.raises(ValueError):
        resolve(cfg(), catalog, a)


def test_dashboard(monkeypatch):
    app = FastAPI()
    mount(app, cfg(), None)
    monkeypatch.setenv("AXICON_STAGE", "integration")
    monkeypatch.setenv("AXICON_DASH_USER", "test")
    monkeypatch.setenv("AXICON_DASH_PASSWORD", "demo")
    with TestClient(app) as client:
        for path in ["/dashboard", "/dashboard/status"]:
            assert client.get(path).status_code == 401
        page = client.get("/dashboard", auth=("test", "demo"))
        assert page.status_code == 200
        assert "Prometheus metrics" not in page.text


def test_failed_comparison(tmp_path):
    with pytest.raises(ValueError):
        match({"tracks": [{"track_id": 1}]}, {"tracks": [{"track_id": 2}]}, tmp_path)
    (tmp_path / "suite.json").write_text("[]")
    with pytest.raises(ValueError):
        certify(cfg(), tmp_path, "integration", tmp_path)
    assert not json.loads((tmp_path / "integration/comparison.json").read_text())[
        "passed"
    ]


def test_replicas_use_platform_metrics():
    catalog = read(ROOT / "organization/catalog.yaml")
    answers = read(ROOT / "organization/answers.yaml")
    plan = resolve(cfg(), catalog, answers)["integration"]
    docs = manifests({**plan, "replicas": 3}, "example.invalid/sam:local")
    assert docs[0]["spec"]["replicas"] == 3
    assert {"ServiceMonitor", "PrometheusRule"} <= {d["kind"] for d in docs}
    assert sum(d["kind"] == "Service" for d in docs) == 1
    pod = docs[0]["spec"]["template"]["spec"]
    assert not pod["automountServiceAccountToken"]
    assert all(
        k not in json.dumps(pod) for k in ("AXICON_LIVE_", "AXICON_LOKI_", "8443")
    )


def test_generated_contract_roundtrip():
    from axicon.desk import validate, choices

    catalog = read(ROOT / "organization/catalog.yaml")
    assert "lava" in choices(catalog)["broker"]
    plans = resolve(cfg(), catalog, read(ROOT / "organization/answers.yaml"))
    for name, plan in plans.items():
        doc = contract(plan)
        assert validate(doc, json.loads(json.dumps(doc)))
        steps = pipeline(plans)["compare-" + name]["script"]
        assert "python test_contract.py" in steps
        assert "axicon.evidence" in steps[-2]
