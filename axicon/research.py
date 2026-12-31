"""Static inventory and conservative extraction for self-contained Torch classifiers."""

import ast
import hashlib
import json
import shutil
from pathlib import Path

import yaml


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(root):
    import libcst as cst

    root = Path(root).resolve()
    from .intake import notebook

    if root.is_file() and root.suffix == ".ipynb":
        return notebook(root)
    items = {"models": [], "weights": [], "manual": [], "notebooks": []}
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if (
            not path.is_file()
            or path.is_symlink()
            or any(
                p.startswith(".") or p in {"venv", "build", "__pycache__"}
                for p in rel.parts
            )
        ):
            continue
        if path.suffix in (".pt", ".pth", ".safetensors", ".onnx"):
            items["weights"].append(str(rel))
        elif path.suffix == ".ipynb":
            if path.stat().st_size > 32_000_000:
                items["manual"].append(str(rel))
                continue
            try:
                items["notebooks"].append({**notebook(path), "file": str(rel)})
            except (ImportError, ValueError, KeyError, TypeError):
                items["manual"].append(str(rel))
        elif path.suffix == ".py" and path.stat().st_size < 2_000_000:
            try:
                module = cst.parse_module(path.read_bytes())
            except (cst.ParserSyntaxError, UnicodeError):
                items["manual"].append(str(rel))
                continue
            for n in module.body:
                if isinstance(n, cst.ClassDef) and any(
                    isinstance(f, cst.FunctionDef) and f.name.value == "forward"
                    for f in n.body.body
                ):
                    items["models"].append(f"{rel}:{n.name.value}")
    return items


def extract(path, name):
    import libcst as cst

    module = cst.parse_module(Path(path).read_bytes())
    nodes = []
    for node in module.body:
        code = module.code_for_node(node)
        parsed = ast.parse(code).body
        if len(parsed) != 1:
            continue
        n = parsed[0]
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            keys = {n.name}
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            keys = {a.asname or a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.Assign) and all(
            isinstance(t, ast.Name) for t in n.targets
        ):
            keys = {t.id for t in n.targets}
        else:
            continue
        refs = {
            x.id
            for x in ast.walk(n)
            if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Load)
        }
        nodes.append((keys, refs, n, code))
    if sum(isinstance(n, ast.ClassDef) and n.name == name for _, _, n, _ in nodes) != 1:
        raise ValueError("choose one unambiguous top-level model class")
    need = {name}
    while True:
        size = len(need)
        for keys, refs, _, _ in nodes:
            if need & keys:
                need.update(refs)
        if len(need) == size:
            break
    result = []
    for keys, _, n, code in nodes:
        if not keys & need:
            continue
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            imports = (
                [n.module or ""]
                if isinstance(n, ast.ImportFrom)
                else [a.name for a in n.names]
            )
            import sys

            if getattr(n, "level", 0) or any(
                m.split(".")[0]
                not in sys.stdlib_module_names | {"torch", "torchvision", "numpy"}
                for m in imports
            ):
                raise ValueError("external/local dependency requires reviewed adapter")
        if isinstance(n, ast.Assign):
            ast.literal_eval(n.value)
        result.append(code)
    return "\n".join(result), sorted(need)


ADAPTER = """
import torch
import numpy as np
from axicon import VisionModel

class _Output(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net=net
    def forward(self, x):
        return {"scores": self.net(x)}

class Predictor(VisionModel):
    def load_model(self, weights):
        net=MODEL_CLASS()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        return _Output(net)
    def preprocess(self,tile):
        x=tile.pixels.astype(np.float32)/255
        return (x-np.array(MEAN_VALUES,np.float32)[:,None,None])/np.array(STD_VALUES,np.float32)[:,None,None]
    def postprocess(self,outputs,tile):
        scores=outputs["scores"]
        if scores.ndim!=1: raise ValueError("expected classification vector")
        probs=np.exp(scores-scores.max())
        probs/=probs.sum()
        return {"class_id":int(scores.argmax()),"score":float(probs.max()),"probabilities":probs.tolist()}
    def evaluate(self,predictions,labels):
        if labels is None or labels.shape!=(len(predictions),): raise ValueError("need one label per tile")
        return {"accuracy":float(np.mean([r["class_id"] for r in predictions]==labels))}
"""


def convert(
    source,
    weights,
    destination,
    size,
    mean=None,
    std=None,
    device="cpu",
    drop=0,
    p95=200,
    batch=8,
):
    import numpy as np

    from . import Config

    file, name = source.rsplit(":", 1)
    code, refs = extract(file, name)
    if mean is None and std is None:
        matches = [
            n
            for n in ast.walk(ast.parse(Path(file).read_text()))
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr == "Normalize"
            and len(n.args) == 2
        ]
        if len(matches) != 1:
            raise ValueError("specify mean and std for uint8 input scaled to [0,1]")
        mean, std = [ast.literal_eval(arg) for arg in matches[0].args]
    if (
        not mean
        or not std
        or len(mean) != len(std)
        or not np.isfinite([*mean, *std]).all()
        or min(std) <= 0
    ):
        raise ValueError("invalid normalization")
    c = Config(
        name="classifier",
        version="1",
        entrypoint="algorithm:Predictor",
        weights="weights.pt",
        size=size,
        device=device,
        bands=list(range(1, len(mean) + 1)),
        dtype="uint8",
        sources={"local": "data"},
        engine="torch",
        max_drop=drop,
        p95_ms=p95,
        batch=batch,
        capacity=max(8, batch),
    )
    d = Path(destination)
    d.mkdir(parents=True)
    (d / "algorithm.py").write_text(
        code
        + "\n"
        + ADAPTER.replace("MODEL_CLASS", name)
        .replace("MEAN_VALUES", repr(list(map(float, mean))))
        .replace("STD_VALUES", repr(list(map(float, std))))
    )
    # A standalone ORT adapter removes training and torch from the inference image.
    ort = (
        "import numpy as np\nfrom axicon import VisionModel\nclass Predictor(VisionModel):\n    def preprocess"
        + (d / "algorithm.py")
        .read_text()
        .rsplit("    def preprocess", 1)[1]
        .split("    def evaluate")[0]
    )
    (d / "ort_adapter.py").write_text(ort)
    shutil.copyfile(weights, d / c.weights)
    (d / "axicon.yaml").write_text(
        yaml.safe_dump(c.model_dump(mode="json", exclude_none=True))
    )
    (d / "requirements.txt").write_text(
        "torch\n" + ("torchvision\n" if "torchvision" in code else "")
    )
    record = {
        "model": name,
        "source_sha256": digest(file),
        "weights_sha256": digest(weights),
        "symbols": refs,
        "mean": mean,
        "std": std,
        "size": size,
        "packed": ["algorithm.py", "weights.pt"],
    }
    (d / "migration.json").write_text(json.dumps(record, indent=2))
    return record
