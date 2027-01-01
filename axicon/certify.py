"""Replay immutable upstream evidence without calling external production sinks."""

import asyncio
import base64
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np

from .research import digest


def match(expected, actual, root):
    for key, value in expected.items():
        result = actual[key]
        if key == "flow":
            a = np.load(root / value, allow_pickle=False)
            b = np.frombuffer(
                zlib.decompress(base64.b64decode(result["data"])), dtype="<f4"
            ).reshape(result["shape"])
            np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-5)
        elif key in {"tracks", "detections", "masks"}:
            for reference, row in zip(value, result, strict=True):
                if set(reference) != set(row):
                    raise ValueError("output fields changed")
                for field, v in reference.items():
                    if field in {"score", "xyxy"}:
                        np.testing.assert_allclose(row[field], v, rtol=1e-5, atol=1e-4)
                    elif v != row[field]:
                        raise ValueError(f"{field} mismatch")
        elif value != result:
            raise ValueError(f"{key} mismatch")


def replay(c, root, cases, endpoint=None, quality=None, reviews=None):
    # A non-zero tolerance is a labeled task budget, never a float tolerance.
    evaluator = None
    if (
        quality is not None
        and c.max_drop
        and all(case.get("label") is not None for case in cases)
    ):
        from . import load

        if c.quality_metric:
            evaluator = load(c.quality_metric)
        elif c.native and c.native.task == "detection":
            from .quality import detection

            def evaluator(predictions, labels):
                items = []
                for row in predictions:
                    boxes = row["detections"]
                    items.append(
                        dict(
                            boxes=[b["xyxy"] for b in boxes],
                            scores=[b["score"] for b in boxes],
                            labels=[b["class_id"] for b in boxes],
                        )
                    )
                return {"map": detection(items, labels)["map"]}
        elif not c.native and c.entrypoint:
            evaluator = getattr(load(c.entrypoint)(), "evaluate", None)
    actual = []

    def check(case, result):
        if reviews is not None and len(reviews) < 6 and "request" in case:
            reviews.append((case, result))
        expected = case["expected"]
        if evaluator is None:
            match(expected, result, root)
        else:
            actual.append({k: result[k] for k in expected})

    def finish():
        if quality is None:
            return
        if evaluator is None:
            quality["gate"] = "reference parity"
            return
        labels = np.asarray([case["label"] for case in cases])
        baseline = evaluator([case["expected"] for case in cases], labels)
        scores = evaluator(actual, labels)
        if not baseline or baseline.keys() != scores.keys():
            raise ValueError("missing quality metrics")
        quality.update(gate="labeled", max_drop=c.max_drop, metrics={})
        for key, score in scores.items():
            ref = float(baseline[key])
            score = float(score)
            if not 0 <= score <= 1 or not 0 <= ref <= 1:
                raise ValueError("invalid quality score")
            quality["metrics"][key] = dict(
                reference=ref, candidate=score, drop=ref - score
            )
            if ref - score > c.max_drop + 1e-12:
                raise ValueError(f"quality gate: {key}")

    if c.video:
        from . import Camera
        from .video_runtime import Runner

        rows = []

        async def capture(row):
            if "index" in row:
                rows.append(row)

        v = c.video
        v.mode = "offline"
        v.sink = v.clips_dir = v.checkpoint_dir = None
        from .video_formats import recording

        v.streams = {"review": Camera(uri=str(recording(root)))}
        v.max_frames = len(cases)
        stats = asyncio.run(Runner(c, capture).run())
        for row, case in zip(rows, cases, strict=True):
            if row["index"] != case["index"]:
                raise ValueError("frame order")
            check(case, row["result"])
        finish()
        return stats["fps"], stats["streams"]["review"]["p95_ms"], "video post-decode"
    from fastapi.testclient import TestClient

    from .service import create_app

    c.amqp = None
    c.sources = {"local": str(root)}
    c.fetch = {}
    times = []
    import httpx

    with (
        httpx.Client(base_url=endpoint, timeout=c.timeout + 15, trust_env=False)
        if endpoint
        else TestClient(create_app(c), raise_server_exceptions=True)
    ) as client:

        def predict(item):
            i, case = item
            body = {**case["request"], "model_version": c.version, "request_id": str(i)}
            start = time.perf_counter()
            r = client.post("/v1/predict", json=body)
            elapsed = time.perf_counter() - start
            r.raise_for_status()
            return elapsed, r.json()

        from concurrent.futures import ThreadPoolExecutor

        concurrency = min(c.capacity, c.vision.profile.concurrency) if c.vision else 1
        start = time.perf_counter()
        if concurrency > 1:
            with ThreadPoolExecutor(concurrency) as pool:
                responses = list(pool.map(predict, enumerate(cases)))
        else:
            responses = list(map(predict, enumerate(cases)))
        duration = time.perf_counter() - start
        if c.vision and quality is not None and not endpoint:
            from prometheus_client.parser import text_string_to_metric_families

            samples = {
                s.name: s.value
                for family in text_string_to_metric_families(
                    client.get("/metrics").text
                )
                for s in family.samples
                if s.labels.get("stage") == "vlm_ttft"
            }
            count = samples.get("axicon_stage_seconds_count", 0)
            if count:
                quality["mean_ttft_ms"] = (
                    1000 * samples["axicon_stage_seconds_sum"] / count
                )
            quality["concurrency"] = concurrency
        for case, (elapsed, result) in zip(cases, responses, strict=True):
            times.append(elapsed)
            check(case, result)
    finish()
    return (
        len(times) / (duration if c.vision else sum(times)),
        float(np.percentile(times, 95) * 1000),
        "loopback HTTP including pixel reads"
        if endpoint
        else "in-process HTTP including pixel reads",
    )


def certify(c, suite, stage, output, min_rate=0, p95=None, endpoint=None):
    from jinja2 import Environment

    reviews = [] if os.getenv("AXICON_REVIEW_PIXELS") == "1" else None
    d = Path(output) / stage
    d.mkdir(parents=True, exist_ok=True)
    summary = {
        "stage": stage,
        "component": c.name,
        "version": c.version,
        "commit": os.getenv("CI_COMMIT_SHA", "local"),
        "task": c.native.task if c.native else "custom",
        "passed": False,
        "min_rate": min_rate,
        "max_p95_ms": p95,
    }
    try:
        root = Path(suite).resolve()
        cases = json.loads((root / "suite.json").read_text())
        if not cases or any(not r["expected"] or not r["ms"] > 0 for r in cases):
            raise ValueError("missing independent evidence")
        ref = [r["ms"] for r in cases]
        summary.update(
            samples=len(cases),
            suite_sha256=digest(root / "suite.json"),
            research_per_s=1000 / float(np.mean(ref)),
            research_p95_ms=float(np.percentile(ref, 95)),
        )
        if c.weights:
            summary["weights_sha256"] = digest(c.weights)
        q = None
        if c.vision and not endpoint:
            q = summary["quality"] = {}
            summary["task"] = c.vision.task
        if os.getenv("AXICON_AITUNE_DIR") and not endpoint:
            q = summary["quality"] = {}
            summary["artifact_sha256"] = digest(
                Path(os.environ["AXICON_AITUNE_DIR"]) / "model.ait"
            )
        rate, latency, scope = replay(
            c.model_copy(deep=True), root, cases, endpoint, q, reviews
        )
        summary.update(
            service_per_s=rate,
            service_p95_ms=latency,
            measurement=scope,
            matched=len(cases),
        )
        if rate < min_rate or (p95 is not None and latency > p95):
            raise ValueError("service budget exceeded")
        from .evidence import baseline

        baseline(summary)
        summary["passed"] = True
    except Exception as e:
        summary["failure"] = type(e).__name__
        raise
    finally:
        (d / "comparison.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False)
        )
        html = Environment(
            autoescape=True
        ).from_string("""<!doctype html><meta charset=utf-8><title>Axicon replay</title>
<style>body{margin:4%;font:16px system-ui;color:#183149}td,th{padding:.6em;text-align:left}tr:nth-child(odd){background:#e7f5f2}</style>
<h1>{{s.component}} · {{s.stage}}</h1><h2>{{"PASS" if s.passed else "BLOCKED"}}</h2>
<p>Research timing covers the reference function. Service timing covers the scope below. Equality is checked against recorded results, not ground truth.</p>
<table>{% for k,v in s.items() %}<tr><th>{{ k }}</th><td>{{v}}</td></tr>{% endfor %}</table>""")
        panels = []
        for case, result in reviews or []:
            from .evidence import preview

            try:
                panels.append(preview(root, case, result))
            except Exception:
                panels.append("<p>Overlay unavailable</p>")
        (d / "comparison.html").write_text(html.render(s=summary) + "".join(panels))
    return summary
