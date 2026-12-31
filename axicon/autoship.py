"""Static, local profile discovery. Never import the project during discovery."""

import ast
import os
import re
from pathlib import Path

import yaml

from .ship import Recipe
from .studio import local


def files(folder):
    for base, dirs, names in os.walk(folder):
        dirs[:] = sorted(
            d
            for d in dirs
            if not d.startswith(".")
            and d
            not in {
                "tests",
                "test",
                "build",
                "dist",
                "shipments",
                "node_modules",
                "venv",
                "__pycache__",
            }
        )
        for name in sorted(names):
            path = Path(base) / name
            if not path.is_symlink() and path.is_file():
                yield path


def prompts(path):
    import nbformat

    trees = {}
    for i, c in enumerate(nbformat.read(path, 4).cells):
        if c.cell_type != "code":
            continue
        try:
            tree = ast.parse(c.source)
        except SyntaxError:
            continue
        trees[i] = tree
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.Assign, ast.Expr)):
            continue
        call = tree.body[0].value
        if (
            not isinstance(call, ast.Call)
            or not isinstance(call.func, ast.Attribute)
            or call.func.attr != "predict"
            or call.args
        ):
            continue
        kw = {k.arg: k.value for k in call.keywords}
        if (
            kw.keys() - {"box", "point_coords", "point_labels", "multimask_output"}
            or getattr(kw.get("multimask_output"), "value", None) is not False
        ):
            continue
        needed = {n.id for n in ast.walk(call) if isinstance(n, ast.Name)}
        setup = []
        literals = set()
        found = False
        for j in reversed(trees):
            if j == i:
                continue
            nodes = list(ast.walk(trees[j]))
            binds = {
                n.id
                for n in nodes
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
            }
            binds.update(
                n.asname or n.name.split(".")[0]
                for n in nodes
                if isinstance(n, ast.alias)
            )
            setter = not found and any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and n.func.attr == "set_image"
                and ast.dump(n.func.value) == ast.dump(call.func.value)
                for n in nodes
            )
            if not setter and not needed & binds:
                continue
            found |= setter
            setup.append(j)
            needed -= binds
            needed.update(
                n.id
                for n in nodes
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            )
            literals.update(
                n.value
                for n in nodes
                if isinstance(n, ast.Constant) and isinstance(n.value, str)
            )
        if found:
            yield (
                i,
                setup[::-1],
                literals,
                "+".join(
                    k
                    for k, v in kw.items()
                    if k != "multimask_output"
                    and not (isinstance(v, ast.Constant) and v.value is None)
                ),
            )


def options(root, folder, device):
    base = local(root, folder)
    if not base.is_dir():
        raise ValueError("Select a project folder")
    paths = list(files(base))
    name = re.sub("[^a-z0-9]+", "-", base.name.lower()).strip("-")
    name = (name if name[:1].isalpha() else "model-" + name)[:40].rstrip("-")
    weights = [p for p in paths if p.suffix in {".pth", ".pt", ".safetensors", ".ckpt"}]
    if not weights:
        raise ValueError("Add a local checkpoint to the research folder")
    result = {}

    def add(label, w, **kw):
        rel = str(w.relative_to(base))
        result[f"{label} / {rel} / {device}"] = Recipe(
            name=name, weights=rel, device=device, **kw
        )

    from .registry import candidates, exports_loader

    registries = candidates(paths, weights, base, add)
    for path in paths:
        rel = str(path.relative_to(base))
        if (
            path.suffix == ".ipynb"
            and path.stat().st_size <= 16_000_000
            and b"set_image" in path.read_bytes()
        ):
            for i, setup, strings, prompt in prompts(path):
                old = [
                    s
                    for s in strings
                    if s.endswith((".pth", ".pt", ".safetensors", ".ckpt"))
                ]
                if len(old) != 1:
                    continue
                for w in weights:
                    keys = set().union(*(r for r in registries if r & strings))

                    matches = [k for k in keys if k in w.stem]
                    if len(matches) != 1:
                        continue
                    v = matches[0]
                    changes = {s: v for s in keys & strings if s != v}
                    if old[0] != w.name:
                        changes[old[0]] = w.name
                    other = "cuda" if device == "cpu" else "cpu"
                    if other in strings:
                        changes[other] = device
                    add(
                        f"{rel} / cell {i} / {prompt} / {v}",
                        w,
                        source=rel,
                        cell=i,
                        reference_cells=setup,
                        replace_literals=changes,
                        variant=v,
                    )
        if (
            path.name == "__init__.py"
            and path.parent.parent in (base, base / "src")
            and exports_loader(path)
        ):
            for sample in paths:
                if sample.suffix.lower() in {
                    ".jpg",
                    ".png",
                    ".jpeg",
                    ".webp",
                } and sample.parent in (base, base / "samples", base / "images"):
                    image = str(sample.relative_to(base))
                    for w in weights:
                        add(
                            f"Detection / {image}",
                            w,
                            source=".",
                            task="detection",
                            sample=image,
                        )
    if not result:
        raise ValueError(
            "No supported contract. Review the research entrypoint or supply a frozen suite"
        )
    return result


def create(root, folder, device, selection):
    recipes = options(root, folder, device)
    if selection not in recipes:
        raise ValueError("Scan again and select a listed model")
    path = local(root, folder) / "ship.yaml"
    data = recipes[selection].model_dump(mode="json", exclude_none=True)
    with path.open("x") as stream:
        yaml.safe_dump(data, stream, sort_keys=False)
    return str(path.relative_to(root))
