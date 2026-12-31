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


def test_log_reader():
    catalog = read(ROOT / "organization/catalog.yaml")
    a = read(ROOT / "organization/answers.yaml")

    def pod():
        plan = resolve(cfg(), catalog, a)["integration"]
        return manifests(plan, "example.invalid/sam:local")[0]["spec"]["template"][
            "spec"
        ]

    assert "serviceAccountName" not in pod()
    catalog["targets"]["central"]["integration"]["history"] = {
        "gateway": "https://logging-loki-gateway-http.openshift-logging.svc:8080/api/logs/v1/application",
        "reader": "team-log-reader",
        "caConfigMap": "service-ca",
    }
    spec = pod()
    assert spec["serviceAccountName"] == "team-log-reader"
    assert not spec["automountServiceAccountToken"]
    assert (
        spec["volumes"][-1]["projected"]["sources"][0]["serviceAccountToken"][
            "expirationSeconds"
        ]
        == 3600
    )
    assert "AXICON_LOKI_URL" in {x["name"] for x in spec["containers"][0]["env"]}
    env = {v["name"]: v.get("value") for v in spec["containers"][0]["env"]}
    plan = resolve(cfg(), catalog, a)["integration"]
    resources = manifests(plan, "example.invalid/sam:local")
    peer = next(
        d
        for d in resources
        if d["kind"] == "Service" and d["spec"].get("clusterIP") == "None"
    )
    assert (
        env["AXICON_LIVE_DNS"]
        == peer["metadata"]["name"] + "." + plan["namespace"] + ".svc"
    )
    assert peer["spec"]["ports"][0]["port"] == 8443
    assert peer["spec"]["selector"] == resources[0]["spec"]["selector"]["matchLabels"]
    assert any(v["name"] == "peer-tls" for v in spec["volumes"])
