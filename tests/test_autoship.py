import pytest

from axicon.autoship import create, options
from axicon.ship import prepare


def test_detect(tmp_path):
    pkg = tmp_path / "src" / "model"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "from .model import from_checkpoint\nraise Exception()"
    )
    with pytest.raises(ValueError, match="checkpoint"):
        options(tmp_path, ".", "cpu")
    (tmp_path / "model.pth").touch()
    (tmp_path / "sample.jpg").touch()
    (tmp_path / "other.pt").symlink_to(tmp_path / "model.pth")
    (item,) = options(tmp_path, ".", "cpu")
    with pytest.raises(ValueError):
        create(tmp_path, ".", "cuda", item)
    with pytest.raises(ValueError):
        options(tmp_path, "..", "cpu")
    path = create(tmp_path, ".", "cpu", item)
    assert prepare(tmp_path, path).sample == str(tmp_path / "sample.jpg")
    with pytest.raises(FileExistsError):
        create(tmp_path, ".", "cpu", item)


def test_prompt(tmp_path):
    nb = pytest.importorskip("nbformat")
    cells = [
        "from model import Predictor",
        "raise Exception()",
        "w='orchid.pth'\np=Predictor(w,'orchid','cuda')",
        "image=load()",
        "p.set_image(image)",
        "box=make_box()",
        "p.predict(box=box,multimask_output=False)",
    ]
    nb.write(
        nb.v4.new_notebook(cells=[nb.v4.new_code_cell(c) for c in cells]),
        tmp_path / "demo.ipynb",
    )
    (tmp_path / "model.py").write_text("models={'orchid':big,'iris':small}")
    (tmp_path / "iris.pth").touch()
    (p,) = options(tmp_path, ".", "cpu").values()
    assert p.reference_cells == [0, 2, 3, 4, 5]
    assert p.replace_literals == {
        "orchid.pth": "iris.pth",
        "orchid": "iris",
        "cuda": "cpu",
    }


def test_registered_alias_and_noise(tmp_path):
    pytest.importorskip("torchvision")
    (tmp_path / "model.py").write_text(
        "from torchvision.models.optical_flow import raft_large as build\nnet=build(weights=None)\nraise RuntimeError()"
    )
    (tmp_path / "random.pth").touch()
    (tmp_path / "clip.mp4").touch()
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "ad.mp4").touch()
    (item,) = options(tmp_path, ".", "cpu")
    assert "unverified" in item
    plan = prepare(tmp_path, create(tmp_path, ".", "cpu", item))
    assert plan.source.endswith(":raft_large")
    assert plan.task == "dense"
    assert plan.sample == str(tmp_path / "clip.mp4")


def test_generic_dispatch(tmp_path, monkeypatch):
    from axicon import registry

    monkeypatch.setattr(
        registry,
        "builders",
        lambda: {"novel": ("torchvision.models.foo:novel", "detection", "e3b0c442")},
    )
    monkeypatch.setattr(registry, "has_masks", lambda _: False)
    for name in ("model.pth", "sample.jpg", "video.mp4"):
        (tmp_path / name).touch()
    assert {p.task for p in options(tmp_path, ".", "cpu").values()} == {
        "tracking",
        "detection",
    }
    monkeypatch.setattr(registry, "has_masks", lambda _: True)
    assert "segmentation" in {p.task for p in options(tmp_path, ".", "cpu").values()}


def test_brief_is_static(tmp_path):
    from axicon.registry import brief

    (tmp_path / "model.py").write_text(
        "def predict_frames():raise RuntimeError('secret')"
    )
    (tmp_path / "bad.ipynb").write_text("broken")
    (tmp_path / "dummy.py").write_text("# from_checkpoint")
    result = brief(tmp_path)
    assert "predict_frames" in result and "secret" not in result


def test_histogram(monkeypatch):
    monkeypatch.delenv("AXICON_STAGE", raising=False)
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from prometheus_client import CollectorRegistry, Histogram

    from axicon.dashboard import mount

    app = FastAPI()
    r = CollectorRegistry()
    hist = Histogram("axicon_stage_seconds", "test", ["stage"], registry=r)
    for seconds in [0.024, 0.025, 0.300, 12]:
        hist.labels("total").observe(seconds)
    mount(
        app,
        SimpleNamespace(
            name="test", video=None, native=None, engine="python", sources={}
        ),
        SimpleNamespace(ready=True, registry=r, connection=None),
    )
    client = TestClient(app)
    page = client.get("/dashboard").text
    assert '<html lang="en">' in page
    assert "Prometheus metrics" in page
    data = client.get("/dashboard/status").json()
    assert "Image streamer" in data["stages"]
    assert "Pixel source" in data["links"]
    assert not any("א" <= letter <= "ת" for letter in page + str(data))
    assert sum(x["count"] for x in data["buckets"]) == 4
    assert data["buckets"][-1]["count"] == 1
