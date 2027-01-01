import asyncio
import base64
import io
import json
import threading

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from axicon import Config, VLM, Tile
from axicon.vlm import Remote, Verification, validator
from axicon.service import create_app
from axicon.organization import resolve, read, pipeline, manifests, commission
from axicon.vision_ci import select
from axicon.vision_config import Endpoint, Profile

ROOT = Path(__file__).parents[1]
rgb = np.zeros((32, 48, 3), np.uint8)
rgb[:, :, 0] = 230


def config(task="vqa", **kw):
    return Config(
        name="road",
        version="1",
        engine="vllm",
        size=[32, 48],
        dtype="uint8",
        bands=[1, 2, 3],
        sources={"local": "."},
        vision=dict(
            task=task,
            endpoint="road",
            prompt="describe",
            target=dict(url="http://127.0.0.1:8000/v1", model="test"),
            **kw,
        ),
    )


def stream(text, reason="stop"):
    return (
        "data: "
        + json.dumps(
            dict(
                id="a",
                created=1,
                object="chat.completion.chunk",
                model="test",
                choices=[dict(index=0, finish_reason=reason, delta=dict(content=text))],
            )
        )
        + "\n\ndata: [DONE]\n\n"
    ).encode()


def fake(answer, seen):
    def handle(req):
        body = json.loads(req.content)
        seen.append(body)
        assert req.headers["authorization"].startswith("Bearer ")
        if req.url.path == "/v1/embeddings":
            return httpx.Response(
                200,
                json=dict(
                    data=[dict(index=0, object="embedding", embedding=[1.0, 2.0])],
                    model="test",
                    object="list",
                    usage=dict(prompt_tokens=2, total_tokens=2),
                ),
            )
        assert req.url.path == "/v1/chat/completions"
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=stream(answer)
        )

    return httpx.MockTransport(handle)


@pytest.mark.parametrize(
    "task,answer,expected,opts",
    [
        ("vqa", "right", {"answer": "right"}, {}),
        ("captioning", "truck", {"answer": "truck"}, {}),
        ("grounding", '{"boxes":[[0,0,0.5,1]]}', {"boxes": [[0, 0, 24, 32]]}, {}),
        (
            "structured_extraction",
            '{"n":2}',
            {"result": {"n": 2}},
            {
                "output": {
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                    "additionalProperties": False,
                }
            },
        ),
        (
            "visual_verification",
            '{"found":true,"explanation":"truck"}',
            {"found": True, "explanation": "truck"},
            {},
        ),
        ("visual_comparison", "same", {"answer": "same"}, {}),
        (
            "visual_classification",
            '{"label":"truck"}',
            {"label": "truck"},
            {"classes": ["car", "truck"]},
        ),
        ("embedding", "", {"embedding": [1.0, 2.0]}, {}),
        ("video_qa", "turn", {"answer": "turn"}, {}),
    ],
)
def test_tasks(task, answer, expected, opts, monkeypatch):
    seen = []
    init = VLM.__init__
    monkeypatch.setattr(
        VLM,
        "__init__",
        lambda self, *a, **kw: init(self, *a, transport=fake(answer, seen), **kw),
    )
    c = config("vqa" if task == "video_qa" else task, **opts)
    c.vision.task = task
    r = Remote(c)
    with r.client:
        count = 12 if task == "video_qa" else 2 if task == "visual_comparison" else 1
        assert r.infer([rgb] * count) == expected
        content = seen[0]["messages"][0]["content"]
        assert sum(x["type"] == "image_url" for x in content) == min(count, 8)
        assert np.array_equal(
            np.array(
                Image.open(
                    io.BytesIO(
                        base64.b64decode(content[0]["image_url"]["url"].split(",")[1])
                    )
                )
            ),
            rgb,
        )


@pytest.mark.parametrize(
    "url",
    [
        "http://unsafe.example/v1",
        "https://key@host/v1",
        "https://host/v1?token=x",
        "file:///tmp/a",
    ],
)
def test_target(url):
    with pytest.raises(ValueError):
        Endpoint(model="x", url=url)


def test_invalid():
    with pytest.raises(ValueError):
        validator({"$ref": "https://example.com"})
    with VLM(
        "t", base_url="http://localhost/v1", transport=fake('{"found":"yes"}', [])
    ) as v:
        with pytest.raises(ValueError):
            v.ask(rgb, "truck?", Verification)
    with VLM(
        "t",
        base_url="http://localhost/v1",
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, content=stream("x", "length"))
        ),
    ) as v:
        with pytest.raises(ValueError):
            v.ask(rgb, "truck?")


def test_hybrid(monkeypatch):
    r = Remote(config("visual_verification"))
    r.v.verify_below = 0.7
    r.v.max_crops = 1
    seen = []
    monkeypatch.setattr(
        r, "infer", lambda crop: seen.append(crop.shape) or {"found": True}
    )
    rows = [dict(xyxy=[0, 0, 12, 8], score=s) for s in [0.9, 0.3, 0.5]]
    with r.client:
        r.verify(
            dict(detections=rows), Tile(rgb.transpose(2, 0, 1), np.ones((32, 48), bool))
        )
    assert seen == [(10, 15, 3)]
    assert (
        "verification" not in rows[0]
        and rows[1]["verification"]["found"]
        and rows[2]["verification_skipped"]
    )


def test_select():
    v = config().vision
    v.candidates = [Profile(long_edge=512), Profile(long_edge=256)]

    def measure(p):
        if p.long_edge == 256:
            raise ValueError("bad quality")
        return dict(passed=True, service_per_s=1000 / p.long_edge, suite_sha256="a")

    log = []
    assert select(v, measure, log).long_edge == 512
    assert len(log[1]["runs"]) == 3 and "failure" in log[2]


def catalog():
    cat = read(ROOT / "examples/organization/catalog.yaml")
    cat["models"] = {
        "road": {
            "integration": dict(
                url="https://test.example/v1", secret="key-test", model="a"
            ),
            "production": dict(
                model="b",
                server=dict(
                    image="vllm/vllm-openai:v0.14.0", pvc="weights", product="NVIDIA-L4"
                ),
            ),
        }
    }
    return cat, read(ROOT / "examples/organization/answers.yaml")


def test_commission(tmp_path):
    c = config()
    cat, a = catalog()
    plans = resolve(c, cat, a)
    assert plans["integration"]["bindings"]["AXICON_VLM_KEY"] == "key-test"
    pod = manifests(plans["production"], "img")[0]["spec"]["template"]["spec"]
    assert (
        pod["containers"][1]["name"] == "vllm"
        and pod["containers"][1]["resources"]["limits"]["nvidia.com/gpu"] == "1"
    )
    assert "127.0.0.1" in pod["containers"][1]["args"]
    assert "vision_ci" in pipeline(plans)["compare-integration"]["script"][-2]
    commission(c, cat, a, tmp_path / "op")
    assert "[vlm]" in (tmp_path / "op/component/requirements.txt").read_text()
    assert read(tmp_path / "op/catalog.yaml")["models"] == cat["models"]


@pytest.fixture
def local_server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(req)
            text = req["messages"][0]["content"][-1]["text"]
            data = stream(
                '{"found":true,"explanation":"truck"}'
                if "response_format" in req
                else text
            )
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as srv:
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        try:
            yield "http://127.0.0.1:%s/v1" % srv.server_port, seen
        finally:
            srv.shutdown()
            thread.join()


def image_request(root):
    (root / "r1").mkdir()
    Image.fromarray(rgb).save(root / "r1/car.png")
    return dict(
        request_id="car",
        model_version="1",
        source="local",
        revision="r1",
        image_id="car.png",
        window=dict(x=0, y=0, width=48, height=32),
    )


def test_http_vision(local_server, tmp_path, monkeypatch):
    from axicon.certify import certify

    url, seen = local_server
    c = config()
    c.vision.target.url = url
    c.vision.prompt = ""
    c.sources["local"] = str(tmp_path)
    req = image_request(tmp_path)
    with TestClient(create_app(c)) as cli:
        assert cli.post("/v1/predict", json=req).status_code == 422
        assert (
            cli.post("/v1/predict", json=req | dict(question="right")).json()["answer"]
            == "right"
        )
        assert "vlm_ttft" in cli.get("/metrics").text
    cases = [
        dict(request=req | dict(question=str(i)), expected={"answer": str(i)}, ms=1)
        for i in range(12)
    ]
    (tmp_path / "suite.json").write_text(json.dumps(cases))
    certify(c, tmp_path, "integration", tmp_path)
    assert len(seen) == 13
    with VLM("test", base_url=url) as v:
        assert asyncio.run(v.aask(rgb, "x")) == "x"


def test_video_vision(local_server, tmp_path):
    from axicon.video_runtime import Runner
    import cv2

    path = str(tmp_path / "v.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (48, 32))
    for i in range(5):
        writer.write(rgb)
    writer.release()
    url, seen = local_server
    cfg = config().model_dump()
    cfg["vision"].update(task="video_qa")
    cfg["vision"]["target"]["url"] = url
    cfg["video"] = dict(mode="offline", streams={"a": {"uri": path}}, window=3)
    c = Config.model_validate(cfg)
    rows = []

    async def emit(x):
        rows.append(x)

    asyncio.run(Runner(c, emit).run())
    assert len(seen) == 3 and len(seen[0]["messages"][0]["content"]) == 4


@pytest.mark.parametrize("backend", ["vllm", "openai"])
def test_starter(backend, tmp_path, monkeypatch, local_server):
    from axicon.starter import init, benchmark

    monkeypatch.chdir(tmp_path)
    url, seen = local_server
    monkeypatch.setenv("AXICON_VLM_URL", url)
    init("demo", backend)
    monkeypatch.chdir("demo")
    c = Config.model_validate(read("axicon.yaml"))
    asyncio.run(benchmark(c, "request.json", 4))
    assert len(seen) == 5


def test_detector_to_vlm(tmp_path, monkeypatch, local_server):
    url, seen = local_server
    r = image_request(tmp_path)
    (tmp_path / "detector27.py").write_text("""from axicon import VisionModel
class Detector(VisionModel):
    def predict_batch(self,x):return {"s":x[:,0,0,0]}
    def postprocess(self,out,tile):
        return {"detections":[{"score":s,"xyxy":[0,0,10,10]} for s in (.4,.99)]}
""")
    monkeypatch.syspath_prepend(str(tmp_path))
    d = config().model_dump()
    d.update(
        engine="python",
        entrypoint="detector27:Detector",
        sources={"local": str(tmp_path)},
    )
    d["vision"].update(task="visual_verification", verify_below=0.6, prompt="Truck?")
    d["vision"]["target"]["url"] = url
    with TestClient(create_app(Config.model_validate(d))) as cli:
        a, b = cli.post("/v1/predict", json=r).json()["detections"]
        assert a["verification"]["found"] and "verification" not in b and len(seen) == 1


@pytest.mark.parametrize("reject", [False, True])
def test_promotion(tmp_path, monkeypatch, reject):
    import subprocess
    from axicon import vision_ci as job
    from axicon.research import digest

    cat, a = catalog()
    c = config()
    c.vision.candidates = [Profile(long_edge=384)]
    commission(c, cat, a, tmp_path / "op")
    monkeypatch.chdir(tmp_path / "op")
    Path("manifests").mkdir()
    root = tmp_path / "suite"
    (root / "tuning").mkdir(parents=True)
    for name in ("", "tuning"):
        (root / name / "suite.json").write_text(
            json.dumps([{"request": {"image_id": name or "gold"}}])
        )
    for k, v in {
        "AXICON_INTEGRATION_SUITE": str(root),
        "AXICON_INTEGRATION_NETWORK": "restricted",
        "AXICON_INTEGRATION_VLM_KEY": "private",
        "CI_COMMIT_REF_PROTECTED": "true",
    }.items():
        monkeypatch.setenv(k, v)
    calls = []

    def pod(*args, **kw):
        calls.append(args)
        if args[0] != "run":
            return
        suite = Path(next(x for x in args if x.endswith(":/fixtures:ro")).split(":")[0])
        out = (
            Path(next(x for x in args if x.endswith(":/reports:rw")).split(":")[0])
            / "integration"
        )
        out.mkdir(exist_ok=True)
        if reject and "test-vlm" in args:
            raise subprocess.CalledProcessError(1, "podman")
        edge = read(out.parent / "axicon.yaml")["vision"]["profile"]["long_edge"]
        (out / "comparison.json").write_text(
            json.dumps(
                dict(
                    passed=True,
                    service_per_s=1 / edge,
                    suite_sha256=digest(suite / "suite.json"),
                )
            )
        )
        (out / "comparison.html").write_text("result")

    monkeypatch.setattr(job, "pod", pod)
    job.compare("integration", "test", "1", "100")
    report = Path("reports/integration/vision.json").read_text()
    assert json.loads(report)["selected"]["long_edge"] == (1536 if reject else 384)
    assert any(cmd[0] == "tag" for cmd in calls) == (not reject)
    assert "private" not in report + str(calls)
    assert Path("manifests/integration.yaml").exists()


def test_dedicated_cleanup(monkeypatch, tmp_path):
    from axicon import vision_ci
    from types import SimpleNamespace

    cat, a = catalog()
    v = Config.model_validate(resolve(config(), cat, a)["production"]["config"]).vision
    (tmp_path / "weights").mkdir()
    monkeypatch.setenv("AXICON_PRODUCTION_MODELS", str(tmp_path))
    cmds = []

    def pod(*args, **kwargs):
        cmds.append(args)
        return SimpleNamespace(stdout="sidecar")

    monkeypatch.setattr(vision_ci, "pod", pod)
    with pytest.raises(RuntimeError):
        with vision_ci.network(v, "AXICON_PRODUCTION") as flags:
            assert flags == ["--network", "container:sidecar"]
            raise RuntimeError("simulate unsuccessful trial")
    assert cmds[-1] == ("rm", "-f", "sidecar")
    assert "none" in cmds[0] and "--max-num-seqs" in cmds[0]


def test_mixed_servers():
    c = config("visual_verification")
    c.vision.verify_below = 0.6
    c.engine = "triton"
    c.entrypoint = "detector:Model"
    cat, a = catalog()
    for target in cat["models"]["road"].values():
        target["triton_secret"] = "detector-address"
    for plan in resolve(c, cat, a).values():
        assert plan["bindings"]["TRITON_URL"] == "detector-address"


def test_boolean():
    with VLM(
        "test", base_url="http://localhost/v1", transport=fake('{"answer":false}', [])
    ) as v:
        assert v.ask(rgb, "truck?", bool) is False
