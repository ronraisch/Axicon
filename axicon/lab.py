"""Local research replay, evidence and release gates."""

import json
import os
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from .research import digest


def compare(stages, atol=1e-5):
    base, *others = stages
    if any(list(row) != list(base) for row in others):
        raise ValueError("stage keys or order differ")
    for key, value in base.items():
        a = np.asarray(value)
        for i, row in enumerate(others, 1):
            b = np.asarray(row[key])
            reason = None
            if a.shape != b.shape:
                reason = "shape"
            elif a.dtype != b.dtype:
                reason = "dtype"
            elif not np.allclose(a, b, atol=atol, rtol=0):
                reason = "values"
            if reason:
                return {
                    "first": key,
                    "variant": i,
                    "reason": reason,
                    "shapes": [a.shape, b.shape],
                    "dtypes": [str(a.dtype), str(b.dtype)],
                    "max_abs": float(np.max(np.abs(a.astype(float) - b)))
                    if a.shape == b.shape and a.size
                    else None,
                }
    return {"first": None}


def provenance(c, files):
    packages = {}
    for p in [
        "torch",
        "torchvision",
        "onnxruntime",
        "numpy",
        "axicon-serving",
        "av",
        "optuna",
    ]:
        try:
            packages[p] = version(p)
        except PackageNotFoundError:
            pass
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    hardware = platform.machine()
    if c.device == "cuda":
        import torch

        hardware = torch.cuda.get_device_name()
    elif Path("/proc/cpuinfo").exists():
        hardware = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            hardware,
        )
    return {
        "commit": commit,
        "python": sys.version.split()[0],
        "hardware": hardware,
        "packages": packages,
        "sha256": {Path(f).name: digest(f) for f in files if f and Path(f).is_file()},
    }


def record(folder, summary, rows):
    from jinja2 import Environment

    d = Path(folder)
    (d / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    html = Environment(autoescape=True).from_string("""<!doctype html><meta charset="utf-8">
<title>Axicon · Release</title><style>body{font:16px system-ui;margin:4%;color:#183049}td,th{padding:9px;text-align:left}tr:nth-child(even){background:#eff6f6}pre{white-space:pre-wrap}strong{color:#006453}</style>
<h1>Axicon · {{s.name}}</h1><strong>{{s.status}}</strong>
<h2>Selected configuration</h2><pre>{{s.selected|tojson(indent=2)}}</pre>
<h2>Independent evaluation</h2><pre>{{s.holdout|tojson(indent=2)}}</pre>
<h2>Trials</h2><table><tr>{% for k in keys %}<th>{{k}}</th>{% endfor %}</tr>
{% for r in rows %}<tr>{% for k in keys %}<td>{{r.get(k,"")}}</td>{% endfor %}</tr>{% endfor %}</table>
<h2>Evidence</h2><pre>{{s|tojson(indent=2)}}</pre>""")
    (d / "release.html").write_text(
        html.render(
            s=summary, rows=rows, keys=list(dict.fromkeys(k for r in rows for k in r))
        )
    )
    if os.getenv("MLFLOW_TRACKING_URI"):
        import mlflow

        mlflow.set_experiment("Axicon")
        with mlflow.start_run(run_name=summary["name"]):
            mlflow.log_params(summary["selected"])
            mlflow.log_metrics(
                {
                    k: v
                    for k, v in summary["holdout"].items()
                    if isinstance(v, (float, int))
                }
            )
            mlflow.log_metrics(
                {
                    k: v
                    for k, v in summary["holdout"].get("quality", {}).items()
                    if isinstance(v, (float, int))
                }
            )
            for f in ["summary.json", "release.html"]:
                mlflow.log_artifact(str(d / f))


def predict(c, x):
    from . import Tile
    from .engine import Engine

    e = Engine(c)
    inp = np.stack([e.model.preprocess(Tile(p, np.ones(c.size, bool))) for p in x])
    scores = np.stack(
        [
            r["scores"]
            for i in range(0, len(x), c.batch)
            for r in e.run(inp[i : i + c.batch])
        ]
    )
    return {"normalized": inp, "scores": scores, "classes": scores.argmax(1)}


def release(c, tune, holdout, output, image):
    from .deploy import render
    from .optimize import optimize
    from .package import package
    from .quality import classification

    d = Path(output)
    if d.is_absolute() or ".." in d.parts:
        raise ValueError("choose a relative release directory")
    if c.video:
        raise ValueError("use optimize-video")
    with np.load(holdout, allow_pickle=False) as f:
        pixels, truth = f["pixels"], f["labels"]
        ref = {k: f[k] for k in ["normalized", "scores"]}
        ref["classes"] = ref["scores"].argmax(1)
    with np.load(tune, allow_pickle=False) as t:
        seen = {hash(p.tobytes()) for p in t["pixels"]}
        if any(hash(p.tobytes()) in seen for p in pixels):
            raise ValueError("overlapping pixels")
    # Never use holdout metrics for candidate selection.
    base = predict(c, pixels)
    diff = compare([ref, base], 1e-4)
    if diff["first"]:
        raise ValueError(f"research mismatch {diff}")
    winner = optimize(c, tune, holdout, d)
    opt = predict(winner, pixels)
    stats = json.loads((d / "holdout.json").read_text())
    stats["classification"] = {
        key: classification(data["scores"], truth)
        for key, data in zip(["research", "service", "optimized"], [ref, base, opt])
    }
    stats["first_difference"] = compare([ref, base, opt])
    stats["disagreements"] = int(np.sum(ref["classes"] != opt["classes"]))
    np.savez_compressed(
        d / "comparison.npz",
        pixels=pixels,
        labels=truth,
        research=ref["scores"],
        service=base["scores"],
        optimized=opt["scores"],
    )
    summary = {
        "name": c.name,
        "status": "Passed classification and latency gates",
        "selected": {
            k: getattr(winner, k)
            for k in ("engine", "batch", "precision", "device", "cpu_threads")
        },
        "holdout": stats,
        "environment": provenance(
            c,
            [
                tune,
                holdout,
                "algorithm.py",
                "axicon.yaml",
                "migration.json",
                c.weights,
                winner.weights,
            ],
        ),
    }
    packed = winner
    if (
        winner.engine == "onnx"
        and Path("ort_adapter.py").exists()
        and Path("migration.json").exists()
    ):
        packed = winner.model_copy(update={"entrypoint": "ort_adapter:Predictor"})
        if compare([opt, predict(packed, pixels)])["first"]:
            raise ValueError("ORT packaging drift")
    package(packed, d / "image", [], minimal=packed is not winner)
    (d / "openshift.yaml").write_text(render(winner, image))
    record(d, summary, json.loads((d / "trials.json").read_text()))
    return summary
