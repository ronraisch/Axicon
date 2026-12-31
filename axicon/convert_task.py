"""Discover a public inference protocol and freeze a reproducible service."""

import inspect
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from importlib import import_module, metadata
import yaml
from . import Config, Native
from .research import digest


def one(values, kind):
    if len(values) != 1:
        raise ValueError(
            f"expected one {kind}, found {values}. Specify a factory or variant explicitly."
        )
    return values[0]


def discover(source, weights, task, variant, threshold):
    repo = Path(source)
    if repo.is_dir():
        packages = [
            p.parent.name
            for root in [repo, repo / "src"]
            for p in root.glob("*/__init__.py")
            if p.parent.name not in ("tests", "scripts", "examples", "docs")
            and not p.parent.name.startswith("_")
        ]
        name = one(packages, "package")
        factory = None
    else:
        name, _, factory = source.partition(":")
    mod = import_module(name)
    kw = {"task": task, "module": name, "threshold": threshold}
    if factory:
        builder = getattr(mod, factory)
        if "weights" in inspect.signature(builder).parameters:
            return Native(**kw, protocol="vision", factory=factory)
        raise ValueError("expected a torchvision weights builder")
    public = {k: v for k, v in vars(mod).items() if not k.startswith("_")}
    predictors = [
        k
        for k, v in public.items()
        if inspect.isclass(v) and hasattr(v, "set_image") and hasattr(v, "predict")
    ]
    if predictors and task == "segmentation":
        key = one(
            [
                k
                for k, v in public.items()
                if isinstance(v, dict) and v and all(callable(f) for f in v.values())
            ],
            "model registry",
        )
        choices = public[key]
        if not variant:
            variant = one(
                [k for k in choices if k != "default" and k in Path(weights).stem],
                "checkpoint variant",
            )
        if variant not in choices:
            raise ValueError(f"choose one of {list(choices)}")
        return Native(
            **kw,
            protocol="prompt",
            factory=key,
            variant=variant,
            predictor=one(predictors, "predictor"),
        )
    if callable(public.get("from_checkpoint")) and task in (
        "detection",
        "segmentation",
        "tracking",
    ):
        return Native(**kw, protocol="predict", factory="from_checkpoint")
    raise ValueError(
        "no supported inference protocol. Supply an installed module:factory with a torchvision weights contract"
    )


def migrate(
    source,
    weights,
    destination,
    size,
    task,
    variant=None,
    device="cpu",
    threshold=0.5,
    batch=1,
    tracker="byte",
    name="vision",
    p95=200,
    cell=None,
    notebook_weights=None,
):
    w = Path(weights).resolve(strict=True)
    if not re.fullmatch(
        r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*\.(pt|pth|ckpt|safetensors)", w.name
    ):
        raise ValueError("unsupported checkpoint filename")
    call = None
    if Path(source).suffix == ".ipynb":
        from .intake import entry

        nb = Path(source).resolve()
        source, call = entry(source, notebook_weights or w, cell)
        for root in [nb.parent, nb.parent.parent]:
            if (
                (root / "setup.py").is_file() or (root / "pyproject.toml").is_file()
            ) and (
                (root / source / "__init__.py").is_file()
                or (root / "src" / source / "__init__.py").is_file()
            ):
                source = str(root)
                break
    s = discover(source, w, task, variant, threshold)
    if call is not None and (
        s.protocol != "prompt"
        or call.get("multimask") is not False
        or set(call["arguments"])
        - {"point_coords", "point_labels", "box", "multimask_output"}
    ):
        raise ValueError(
            "notebook conversion requires a reviewed single-mask prompt call"
        )
    if task == "dense" and (min(size) < 128 or any(n % 8 for n in size)):
        raise ValueError("flow requires multiples of eight >=128")
    video = (
        {"streams": {"camera1": {"uri": "env://CAMERA_1"}}, "tracker": tracker}
        if task == "tracking"
        else None
    )
    c = Config(
        name=name,
        version="1",
        size=size,
        native=s,
        video=video,
        weights=w.name,
        entrypoint="axicon.native:NativeModel",
        bands=[1, 2, 3],
        dtype="uint8",
        sources={"local": "data"},
        device=device,
        timeout=120 if s.protocol == "prompt" else 30,
        batch=batch,
        capacity=max(batch, 8),
        p95_ms=p95,
    )
    d = Path(destination)
    d.mkdir(parents=True)
    requirements = [
        f"{k}=={metadata.version(k)}" for k in ("torch", "torchvision", "pycocotools")
    ]
    if Path(source).is_dir():
        wheels = d / "wheels"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "wheel",
                "--no-build-isolation",
                "--no-deps",
                "-w",
                str(wheels),
                str(Path(source).resolve()),
            ],
            check=True,
            stdout=sys.stderr,
        )
        whl = one(list(wheels.glob("*.whl")), "wheel")
        c.native.wheel = str(whl.relative_to(d))
        requirements.append(c.native.wheel)
    elif s.module.split(".")[0] != "torchvision":
        dist = one(
            metadata.packages_distributions().get(s.module.split(".")[0], []),
            "distribution",
        )
        requirements.append(f"{dist}=={metadata.version(dist)}")
    shutil.copyfile(w, d / w.name)
    (d / "requirements.txt").write_text("\n".join(requirements) + "\n")
    (d / "axicon.yaml").write_text(
        yaml.safe_dump(c.model_dump(mode="json", exclude_none=True))
    )
    record = {
        "contract": c.native.model_dump(),
        "selected_call": call,
        "weights_sha256": digest(w),
        "dependencies": requirements,
    }
    if c.native.wheel:
        record["wheel_sha256"] = digest(d / c.native.wheel)
    (d / "migration.json").write_text(json.dumps(record, indent=2))
    return record
