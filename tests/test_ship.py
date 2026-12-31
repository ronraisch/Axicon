import json
import httpx
import pytest
import yaml
from axicon.ship import Shipper, prepare


def test_reject_unreviewed_paths(tmp_path):
    f = tmp_path / "ship.yaml"
    f.write_text("name: demo\nsource: ../escape.ipynb\nweights: x.pt\n")
    with pytest.raises(ValueError, match="outside workspace"):
        prepare(tmp_path, f.name)
    (tmp_path / "x.pt").touch()
    f.write_text("name: demo\nsource: x.pt\nweights: x.pt\n")
    with pytest.raises(ValueError, match="frozen suite"):
        prepare(tmp_path, f.name)


def test_ship_loopback_and_rollback(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("libcst")
    from PIL import Image

    (tmp_path / "net.py").write_text("""import torch
from torchvision import transforms
normalization=transforms.Normalize([0.0],[1.0])
class Net(torch.nn.Module):
    def forward(self,x):
        a=x.mean((2,3))
        return torch.cat([a,-a],1)
""")
    torch.save({}, tmp_path / "test.pt")
    folder = tmp_path / "baseline"
    (folder / "v1").mkdir(parents=True)
    Image.new("L", (16, 16), 255).save(folder / "v1/test.png")
    case = dict(
        ms=2,
        request=dict(
            source="local",
            image_id="test.png",
            revision="v1",
            window=dict(x=0, y=0, width=16, height=16),
        ),
        expected={"class_id": 0},
    )
    suite = folder / "suite.json"
    suite.write_text(json.dumps([case]))
    recipe = dict(
        name="tiny",
        task="classification",
        source="net.py:Net",
        weights="test.pt",
        suite="baseline",
    )
    (tmp_path / "ship.yaml").write_text(yaml.safe_dump(recipe))
    manager = Shipper(tmp_path)
    try:
        events = list(manager.ship("ship.yaml"))
        ready = events[-1]
        assert ready["stage"] == "Ready" and ready["report"]["matched"] == 1
        url = ready["url"]
        assert httpx.get(url + "/ready", trust_env=False).status_code == 200
        case["expected"] = {"class_id": 1}
        suite.write_text(json.dumps([case]))
        with pytest.raises(RuntimeError, match="build.log"):
            list(manager.ship("ship.yaml"))
        assert httpx.get(url + "/ready", trust_env=False).status_code == 200
        assert {
            json.loads(f.read_text())["stage"]
            for f in tmp_path.glob("shipments/*/status.json")
        } == {"Ready", "Blocked"}
    finally:
        manager.stop()
    with pytest.raises(httpx.ConnectError):
        httpx.get(url + "/ready", trust_env=False)


def test_selected_cells_and_lossless_replay(tmp_path, monkeypatch):
    nbformat = pytest.importorskip("nbformat")
    pytest.importorskip("pycocotools")
    from axicon.ship_reference import capture
    from axicon.ship import overlay
    from pathlib import Path
    import sys

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", list(sys.path))
    source = tmp_path / "example.ipynb"
    cells = [
        'raise AssertionError("unused cell must not execute")',
        """import numpy as np
class Predictor:
    def set_image(self,image): self.image=image
    def predict(self,box,multimask_output):
        assert box.shape==(1,4) and not multimask_output
        return self.image[None,:,:,0]>100,[.75],None
img=np.full((24,32,3),180,np.uint8)
predictor=Predictor()
device="cuda"
assert device=="cpu"
""",
        "predictor.set_image(img)",
        "box=np.array([1,2,10,20])",
        "masks,_,_=predictor.predict(box=box[None,:],multimask_output=False)",
    ]
    nbformat.write(
        nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(c) for c in cells]),
        source,
    )
    old = source.read_bytes()
    plan = dict(
        source=str(source),
        weights="test.pt",
        variant=None,
        device="cpu",
        reference_cells=[1, 2, 3],
        cell=4,
        replace_literals={"cuda": "cpu"},
    )
    capture(plan, tmp_path / "fixtures")
    assert source.read_bytes() == old
    data = json.loads(Path("fixtures/suite.json").read_text())[0]
    assert data["request"]["prompt"] == {"box": [1, 2, 10, 20]}
    assert data["expected"]["masks"][0]["score"] == 0.75
    assert overlay(tmp_path).startswith("/9j/")
    with pytest.raises(ValueError, match="ordered"):
        capture(dict(plan, reference_cells=[2, 1]), tmp_path / "other")
