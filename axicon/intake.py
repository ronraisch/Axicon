"""Read notebook source and local helpers without executing any cells."""

import ast
from pathlib import Path


def notebook(path):
    import nbformat

    p = Path(path)
    nb = nbformat.read(p, as_version=4)
    modules = set()
    helpers = set()
    evidence = []
    candidates = set()
    skipped = []
    for n, cell in enumerate(nb.cells):
        if cell.cell_type != "code":
            continue
        try:
            tree = ast.parse(cell.source)
        except SyntaxError:
            skipped.append(n)
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = (
                    [node.module]
                    if isinstance(node, ast.ImportFrom)
                    else [v.name for v in node.names]
                )
                for name in names:
                    if not name:
                        continue
                    mod = name.split(".")[0]
                    modules.add(mod)
                    if (p.parent / (mod + ".py")).is_file():
                        helpers.add(mod + ".py")
                if (
                    isinstance(node, ast.ImportFrom)
                    and node.module
                    and any(
                        a.name.endswith(("Predictor", "DETR", "Registry", "_registry"))
                        for a in node.names
                    )
                ):
                    candidates.add(node.module.split(".")[0])
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and node.value.endswith((".pth", ".pt", ".onnx", ".safetensors"))
            ):
                evidence.append({"cell": n, "checkpoint": Path(node.value).name})
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr
                in {
                    "set_image",
                    "predict",
                    "predict_torch",
                    "track",
                    "match",
                    "generate",
                }
            ):
                opts = {
                    k.arg
                    for k in node.keywords
                    if k.arg
                    and not (
                        isinstance(k.value, ast.Constant) and k.value.value is None
                    )
                }
                record = {
                    "cell": n,
                    "method": node.func.attr,
                    "arguments": sorted(opts),
                }
                for kw in node.keywords:
                    if kw.arg == "multimask_output" and isinstance(
                        kw.value, ast.Constant
                    ):
                        record["multimask"] = bool(kw.value.value)
                evidence.append(record)
    return {
        "file": p.name,
        "cells": len(nb.cells),
        "imports": sorted(modules),
        "helpers": sorted(helpers),
        "candidate_packages": sorted(candidates),
        "evidence": evidence,
        "unparsed_cells": skipped,
        "executed": False,
    }


def entry(path, weights, cell):
    data = notebook(path)
    calls = [e for e in data["evidence"] if e.get("method") not in (None, "set_image")]
    names = {e["checkpoint"] for e in data["evidence"] if "checkpoint" in e}
    if names and Path(weights).name not in names:
        raise ValueError(
            f"notebook checkpoint mismatch {sorted(names)}. Verify the baseline first."
        )
    if cell is not None:
        calls = [e for e in calls if e["cell"] == cell]
    if len(calls) != 1:
        raise ValueError("choose an unambiguous --cell index from inspect")
    target = calls[0]
    if (
        target["method"] != "predict"
        or target.get("multimask")
        or "mask_input" in target["arguments"]
    ):
        raise ValueError(
            "this inference call needs review, cannot silently change its output"
        )
    if len(data["candidate_packages"]) != 1:
        raise ValueError("ambiguous imported model package")
    return data["candidate_packages"][0], target
