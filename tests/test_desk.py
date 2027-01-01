import json
import time
import asyncio
from types import SimpleNamespace
import httpx
import pytest
from fastapi.testclient import TestClient
from axicon import desk, Request
from axicon.routing import router
from axicon.rollout import gateway
from axicon.evidence import regression, preview
from axicon.video_tune import decoders, Search

BODY = dict(
    source="sat",
    image_id="tile.png",
    revision="r1",
    request_id="a",
    model_version="active",
    window=dict(x=0, y=0, width=8, height=8),
)


def test_router(tmp_path):
    path = tmp_path / "routes.json"

    def set_version(v):
        path.write_text(
            json.dumps(
                {
                    "sat": dict(url=f"http://sat-{v}", version=v),
                    "air": dict(url="http://air", version="2"),
                }
            )
        )

    def handle(r):
        if r.url.path == "/ready":
            return httpx.Response(503 if r.url.host == "sat-3" else 200)
        return httpx.Response(
            200,
            json=dict(host=r.url.host, version=json.loads(r.content)["model_version"]),
        )

    set_version("1")
    with TestClient(router(path, httpx.MockTransport(handle))) as client:

        def get(**kw):
            return client.post("/v1/predict", json=BODY | kw)

        assert get().json() == {"host": "sat-1", "version": "1"}
        assert get(source="air").json()["host"] == "air"
        assert get(source="http://other").status_code == 422
        set_version("3")
        time.sleep(1.05)
        assert client.get("/ready").json()["stale"]
        assert get().json()["version"] == "1"
        set_version("4")
        time.sleep(1.05)
        assert get().json()["version"] == "4"
        assert get(model_version="1").status_code == 422


def test_rollout():
    def reply(r):
        new = r.url.host == "next"
        if new:
            assert json.loads(r.content)["model_version"] == "2"
        return httpx.Response(
            200, json=dict(class_id=int(new), score=0.51, status="ok", request_id="a")
        )

    with TestClient(
        gateway(
            "http://base",
            "http://next",
            percent=100,
            window=1,
            max_disagreement=0,
            candidate_version="2",
            transport=httpx.MockTransport(reply),
        )
    ) as c:
        assert c.post("/v1/predict", json=BODY).json()["class_id"] == 0
        assert c.get("/status").json()["rollback"]
        assert c.get("/review").json()[0]["disagree"]
        assert c.get("/observations").json()["a"]["source"] == "sat"


def test_drift():
    pytest.importorskip("scipy")
    a = {i: dict(score=0.1, objects=2) for i in range(45)}
    b = {i: dict(score=0.9, objects=2) for i in range(45)}
    assert desk.drift(a, b)["score"]["alert"]
    assert not desk.drift(a, b)["objects"]["alert"]
    assert desk.drift({}, b)["objects"]["status"] == "insufficient data"
    assert (
        desk.learn({"easy": dict(score=0.99), "unsure": dict(score=0.5)}, 1)[0]["id"]
        == "unsure"
    )


def test_budget():
    row = dict(
        passed=True,
        stage="integration",
        measurement="http",
        component="a",
        task="seg",
        service_per_s=50,
        service_p95_ms=20,
    )
    regression(row, row.copy())
    with pytest.raises(ValueError):
        regression(row, row | dict(stage="production"))
    with pytest.raises(ValueError):
        regression(row, row | dict(service_per_s=80))
    assert desk.plan([row], 80, 30, 0)[0]["replicas"] == 2
    assert not desk.plan([row], 80, 30, 0.9)
    assert desk.plan([row | {"quality": {"cam": {"map": 0.92}}}], 80, 30, 0.91)
    c = SimpleNamespace(video=SimpleNamespace(decoder="auto"), device="cuda")
    assert decoders(c, Search()) == ["cpu", "nvdec"]
    assert decoders(c, Search(decoders=["cpu"])) == ["cpu"]


def test_summary(tmp_path):
    assert (
        desk.incident([dict(spans={"fetch": 65, "queue": 12}, failed="fetch", ms=77)])[
            "bottleneck"
        ]
        == "fetch"
    )
    assert list(desk.changes({"key": "old"}, {"key": "new"})) == ["key"]
    manifest = tmp_path / "manifest.json"
    manifest.write_text('{"keep.py":1}')
    for name in ["keep.py", "train.py"]:
        (tmp_path / name).touch()
    assert desk.cleanup(tmp_path, manifest) == ["train.py"]
    doc = dict(
        version="active",
        example=BODY,
        requestSchema=Request.model_json_schema(),
        output={},
    )
    assert desk.validate(doc, doc)
    with pytest.raises(ValueError):
        desk.validate(doc, doc | dict(output={"payload": "other"}))


def test_compare(tmp_path):
    from PIL import Image

    (tmp_path / "r1").mkdir()
    Image.new("RGB", (8, 8)).save(tmp_path / "r1/tile.png")
    case = dict(request=BODY | dict(source="local"), expected={"detections": []})
    assert "Compare overlays" in preview(
        tmp_path, case, dict(detections=[dict(xyxy=[1, 1, 5, 5])])
    )
    case["request"]["image_id"] = "../outside.png"
    with pytest.raises(ValueError):
        preview(tmp_path, case, {})


def test_mcp(tmp_path):
    pytest.importorskip("mcp")
    server = desk.mcp(tmp_path)
    (tmp_path / "recent.json").write_text("[]")

    async def check():
        assert len(await server.list_tools()) == 5
        assert "requests" in str(await server.call_tool("investigate", {}))

    asyncio.run(check())


def test_catalog_and_regression(tmp_path, monkeypatch):
    from axicon.evidence import baseline

    folder = tmp_path / "proj" / "integrations"
    folder.mkdir(parents=True)
    (folder / "production.json").write_text('{"broker":"lava","secret":"hidden"}')
    (entry,) = desk.catalog(tmp_path)
    assert entry["broker"] == "lava" and "secret" not in entry
    report = dict(
        stage="production",
        measurement="http",
        component="worker",
        task="seg",
        service_per_s=100,
        service_p95_ms=50,
        passed=True,
    )
    (tmp_path / "production").mkdir()
    (tmp_path / "production" / "comparison.json").write_text(json.dumps(report))
    monkeypatch.setenv("AXICON_BASELINES", str(tmp_path))
    with pytest.raises(ValueError, match="regression"):
        baseline(report | dict(service_per_s=80))
