"""Small, local tools for the person responsible for a release."""

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from . import Config, Request
from .observe import capacity
from .organization import QUESTIONS, contract, resolve


def read(path):
    import json

    p = Path(path)
    return (
        json.loads(p.read_text())
        if p.suffix == ".json"
        else yaml.safe_load(p.read_text())
    )


def doctor(root, filename="axicon.yaml"):
    root = Path(root)
    c = Config.model_validate(read(root / filename))
    modules = ["prometheus_client", "fastapi", "rasterio"]
    if c.native:
        modules += ["torch", c.native.module.split(".")[0]]
    if c.video:
        modules += ["av", "cv2"]
    if c.amqp:
        modules.append("aio_pika")
    if c.engine == "onnx":
        modules.append("onnxruntime")
    if c.device == "cuda":
        modules.append("torch")
    missing = [m for m in set(modules) if not importlib.util.find_spec(m)]
    return dict(
        component=c.name,
        engine=c.engine,
        device=c.device,
        missing=sorted(missing),
        weights_missing=bool(c.weights and not (root / c.weights).is_file()),
        broker=bool(c.amqp),
        sources=sorted(c.sources),
        python=sys.version.split()[0],
    )


def incident(rows):
    if isinstance(rows, dict):
        rows = rows["recent"]
    totals = Counter()
    failures = Counter()
    for row in rows:
        totals.update(row["spans"])
        if row.get("failed"):
            failures[row["failed"]] += 1
    return dict(
        requests=len(rows),
        failures=dict(failures.most_common()),
        bottleneck=next(iter(dict(totals.most_common())), None),
        total_ms=dict(totals.most_common()),
        p95_ms=float(np.percentile([r["ms"] for r in rows], 95)) if rows else None,
    )


def changes(a, b, prefix=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            name = f"{prefix}.{key}".strip(".")
            if key not in a or key not in b:
                yield name
            else:
                yield from changes(a[key], b[key], name)
    elif a != b:
        yield prefix


def validate(doc, old=None):
    if "example" in doc:
        body = Request.model_validate(doc["example"])
        if (
            body.model_version != doc["version"]
            or doc["requestSchema"] != Request.model_json_schema()
        ):
            raise ValueError("request contract changed")
    elif "timestamp" not in doc["output"]["fields"]:
        raise ValueError("missing frame timestamp")
    if old:
        for key in (
            "path",
            "coordinates",
            "output",
            "requestSchema",
            "task",
            "visionTask",
            "queues",
            "outputQueue",
        ):
            if doc.get(key) != old.get(key):
                raise ValueError(f"contract changed: {key}")
    return {"valid": True}


def choices(catalog):
    return {
        **{
            k: {i: v["label"] for i, v in catalog[g].items()}
            for k, g in QUESTIONS.items()
        },
        "layout": ["standalone", "submodule"],
        "dashboard": ["internal", "enabled"],
    }


def plan(rows, target, p95, floor):
    eligible = []
    for row in rows:
        if row.get("rejected") or row.get("error"):
            continue
        q = row.get("quality")
        if isinstance(q, dict):
            scores = [
                value
                for stream in q.values()
                if isinstance(stream, dict)
                for value in stream.values()
                if isinstance(value, (float, int))
            ]
            q = min(scores, default=None)
        if q is None and floor:
            continue
        if q is not None and not floor <= q <= 1:
            continue
        eligible.append(
            dict(
                row,
                quality_floor=q,
                tiles_s=row.get(
                    "service_per_s", row.get("tiles_s", row.get("median_fps", 0))
                ),
                p95_ms=row.get(
                    "service_p95_ms",
                    row.get("p95_ms", row.get("worst_p95_ms", float("inf"))),
                ),
            )
        )
    return capacity([r for r in eligible if r.get("passed", True)], target, p95)


def learn(rows, limit):
    # One high-priority item per stream/class before spending the remaining budget.
    def priority(r):
        score = r.get("score")
        return (
            bool(r.get("disagree")),
            bool(r.get("label") is not None and r.get("label") != r.get("class_id")),
            -abs(0.5 - score) if score is not None else -1,
        )

    groups = Counter()
    ranked = []
    for key, row in sorted(rows.items(), key=lambda kv: priority(kv[1]), reverse=True):
        group = (row.get("source"), row.get("class_id"))
        ranked.append(
            (
                groups[group],
                dict(
                    id=key, score=row.get("score"), disagree=row.get("disagree", False)
                ),
            )
        )
        groups[group] += 1
    return [r for _, r in sorted(ranked, key=lambda pair: pair[0])[:limit]]


def drift(before, after):
    from scipy.stats import ks_2samp

    results = {}
    for k in ("objects", "score"):
        a, b = (
            [r[k] for r in rows.values() if r.get(k) is not None]
            for rows in (before, after)
        )
        if min(len(a), len(b)) < 30:
            results[k] = dict(status="insufficient data")
            continue
        d, p = ks_2samp(a, b)
        results[k] = dict(
            distance=float(d), p=float(p), alert=bool(d >= 0.2 and p < 0.005)
        )
    return results


def cleanup(root, manifest):
    files = set(read(manifest))
    return sorted(
        str(p.relative_to(root))
        for p in Path(root).rglob("*")
        if p.suffix in (".py", ".ipynb")
        and not any(x.startswith(".") for x in p.relative_to(root).parts)
        and str(p.relative_to(root)) not in files
    )


def catalog(root):
    root = Path(root).resolve()
    items = []
    for f in sorted(root.rglob("integrations/*.json")):
        if not f.resolve().is_relative_to(root) or f.stem not in (
            "integration",
            "production",
        ):
            continue
        doc = read(f)
        items.append(
            dict(
                project=str(f.parent.parent.relative_to(root)),
                stage=f.stem,
                **{
                    k: doc.get(k)
                    for k in (
                        "service",
                        "team",
                        "version",
                        "task",
                        "source",
                        "broker",
                        "queues",
                    )
                },
            )
        )
    return items


def mcp(root):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Axicon")
    root = Path(root).resolve()

    def safe(path):
        if not path.resolve().is_relative_to(root) or path.stat().st_size > 16_000_000:
            raise ValueError("Expected local evidence below 16 MB")
        return path

    @server.tool()
    def check_component() -> dict:
        """Check dependencies and bindings without executing model code."""
        safe(root / "axicon.yaml")
        return doctor(root)

    @server.tool()
    def deployment_choices() -> dict:
        """List named catalog choices, excluding connection details."""
        return choices(read(safe(root / "catalog.yaml")))

    @server.tool()
    def investigate() -> dict:
        """Summarize recent stage timings and failures."""
        return incident(read(safe(root / "recent.json")))

    @server.tool()
    def optimize(target: float, p95: float, min_quality: float) -> list:
        """Rank measured candidates under a quality and latency constraint."""
        return [
            {
                k: r[k]
                for k in ("replicas", "reserved_fps", "p95_ms", "quality", "trial")
                if k in r
            }
            for r in plan(read(safe(root / "trials.json")), target, p95, min_quality)
        ]

    @server.tool()
    def review_release(production: bool = False) -> dict:
        """Check frozen replay evidence for one stage."""
        row = read(
            safe(
                root
                / "reports"
                / ("production" if production else "integration")
                / "comparison.json"
            )
        )
        return {
            k: row.get(k)
            for k in (
                "commit",
                "stage",
                "passed",
                "matched",
                "failure",
                "service_p95_ms",
            )
        }

    return server


def register(commands):
    p = commands.add_parser("ops", help="Local release and incident tools")
    sub = p.add_subparsers(dest="action", required=True)
    for name, args in dict(
        doctor="",
        catalog="folder",
        mcp="",
        incident="recent",
        diff="old new",
        contract="new",
        choices="catalog",
        deploy="catalog answers",
        plan="trials",
        learn="rows",
        drift="before after",
        cleanup="manifest",
        sandbox="",
        replay="request",
        route="routes",
    ).items():
        cmd = sub.add_parser(name)
        for key in args.split():
            cmd.add_argument(key)
        if name == "plan":
            for key, default in [("target", 1.0), ("p95", 1000.0), ("floor", 0.0)]:
                cmd.add_argument("--" + key, type=float, default=default)
        if name in ("sandbox", "replay"):
            cmd.add_argument("--fixtures")
        if name == "learn":
            cmd.add_argument("--limit", type=int, default=50)
        if name == "contract":
            cmd.add_argument("--old")
        if name in ("sandbox", "route"):
            cmd.add_argument("--port", type=int, default=8081)


def run(a):
    root = Path.cwd()
    action = a.action
    if action == "catalog":
        return catalog(a.folder)
    if action == "mcp":
        return mcp(root).run()
    if action == "doctor":
        return doctor(Path(a.config).resolve().parent, Path(a.config).name)
    if action == "incident":
        return incident(read(a.recent))
    if action == "diff":
        return list(changes(read(a.old), read(a.new)))
    if action == "contract":
        return validate(read(a.new), read(a.old) if a.old else None)
    if action == "choices":
        return choices(read(a.catalog))
    if action == "plan":
        return plan(read(a.trials), a.target, a.p95, a.floor)
    if action == "cleanup":
        return cleanup(root, a.manifest)
    if action == "learn":
        return learn(read(a.rows), a.limit)
    if action == "drift":
        return drift(read(a.before), read(a.after))
    import uvicorn

    if action == "route":
        from .routing import router

        return uvicorn.run(router(a.routes), host="127.0.0.1", port=a.port)
    c = Config.model_validate(read(a.config))
    if action == "deploy":
        return {
            stage: contract(p)
            for stage, p in resolve(c, read(a.catalog), read(a.answers)).items()
        }
    from fastapi.testclient import TestClient

    from .service import create_app

    sys.path.insert(0, str(root))
    c.amqp = None
    if c.video:
        raise ValueError("use certify for recorded video")
    if a.fixtures:
        c.sources = {"local": str(Path(a.fixtures).resolve())}
        c.fetch = {}
    app = create_app(c)
    if action == "sandbox":
        return uvicorn.run(app, host="127.0.0.1", port=a.port)
    with TestClient(app) as client:
        return (
            client.post("/v1/predict", json=read(a.request)).raise_for_status().json()
        )
