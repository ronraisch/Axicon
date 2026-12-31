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
        "w='vit_h.pth'\np=Predictor(w,'vit_h','cuda')",
        "image=load()",
        "p.set_image(image)",
        "box=make_box()",
        "p.predict(box=box,multimask_output=False)",
    ]
    nb.write(
        nb.v4.new_notebook(cells=[nb.v4.new_code_cell(c) for c in cells]),
        tmp_path / "demo.ipynb",
    )
    (tmp_path / "vit_b.pth").touch()
    (p,) = options(tmp_path, ".", "cpu").values()
    assert p.reference_cells == [0, 2, 3, 4, 5]
    assert p.replace_literals == {
        "vit_h.pth": "vit_b.pth",
        "vit_h": "vit_b",
        "cuda": "cpu",
    }
