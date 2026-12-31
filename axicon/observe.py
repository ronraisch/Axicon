"""Optional traces, rolling quality signals and resource sampling."""

import os
import time
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache

import numpy as np


@lru_cache
def tracer():
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    return provider.get_tracer("axicon")


@contextmanager
def span(name):
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        with tracer().start_as_current_span(
            name, record_exception=False, set_status_on_exception=False
        ):
            yield
    else:
        yield


class Monitor:
    def __init__(self, limit=1000):
        self.rows = OrderedDict()
        self.limit = limit

    def add(self, key, result, other=None):
        det = result.get("detections", [])
        row = {
            "objects": len(det),
            "class_id": result.get("class_id"),
            "score": result.get("score"),
            "sizes": [
                max(0, x2 - x1) * max(0, y2 - y1)
                for d in det
                if "xyxy" in d
                for x1, y1, x2, y2 in [d["xyxy"]]
            ],
        }
        if det and row["score"] is None:
            row["score"] = float(np.mean([d["score"] for d in det]))
        if other is not None:
            row["disagree"] = result.get("class_id", det) != other.get(
                "class_id", other.get("detections", [])
            )
        if "label" in self.rows.get(key, {}):
            row["label"] = self.rows[key]["label"]
        self.rows[key] = row
        self.rows.move_to_end(key)
        if len(self.rows) > self.limit:
            self.rows.popitem(last=False)

    def label(self, key, y):
        if key not in self.rows or self.rows[key]["class_id"] is None:
            raise KeyError(key)
        self.rows[key]["label"] = y

    def summary(self):
        from collections import Counter

        rows = list(self.rows.values())
        labelled = [r for r in rows if "label" in r]

        def mean(xs):
            return float(np.mean(xs)) if xs else None

        scores = [r["score"] for r in rows if r["score"] is not None]
        output = {
            "samples": len(rows),
            "labelled": len(labelled),
            "mean_score": mean(scores),
            "objects_per_input": mean([r["objects"] for r in rows]),
            "mean_area": mean([v for r in rows for v in r["sizes"]]),
            "classes": dict(
                Counter(str(r["class_id"]) for r in rows if r["class_id"] is not None)
            ),
            "disagreement": mean([r["disagree"] for r in rows if "disagree" in r]),
        }
        if len(scores) >= 20:
            mid = len(scores) // 2
            output["confidence_shift"] = mean(scores[mid:]) - mean(scores[:mid])
        if labelled:
            from sklearn.metrics import precision_recall_fscore_support

            y = [r["label"] for r in labelled]
            pred = [r["class_id"] for r in labelled]
            p, r, f, _ = precision_recall_fscore_support(
                y, pred, average="macro", zero_division=0
            )
            output.update(
                precision=float(p),
                recall=float(r),
                f1=float(f),
                accuracy=float(np.mean(np.equal(y, pred))),
            )
        return output


def capacity(measurements, target_fps, p95_ms, margin=0.2):
    import math

    if target_fps <= 0 or not 0 <= margin < 1:
        raise ValueError("invalid capacity target")
    out = []
    for row in measurements:
        rate = row.get("tiles_s", row.get("median_fps", 0))
        if (
            rate <= 0
            or row.get("error")
            or row.get("rejected")
            or row.get("p95_ms", row.get("worst_p95_ms", float("inf"))) > p95_ms
        ):
            continue
        sustainable = rate * (1 - margin)
        replicas = math.ceil(target_fps / sustainable)
        out.append(
            {
                **row,
                "replicas": replicas,
                "reserved_fps": sustainable,
                "gpu_hours_per_1000": 1000 / (3600 * sustainable)
                if row.get("device") == "cuda"
                else None,
            }
        )
    return sorted(out, key=lambda x: (x["replicas"], -x["reserved_fps"]))


def profile(url, requests, concurrency=4, repeats=3, pid=None):
    import asyncio

    import httpx
    import psutil

    if not requests or not 1 <= concurrency <= 256 or repeats < 1:
        raise ValueError("invalid stress parameters")
    proc = psutil.Process(pid) if pid else None

    async def run():
        from collections import Counter

        totals = Counter()
        rss = []
        times = []
        failures = []
        async with httpx.AsyncClient(
            base_url=url, timeout=30, trust_env=False
        ) as client:
            jobs = iter(requests * repeats)

            async def worker():
                for req in jobs:
                    t = time.monotonic()
                    try:
                        r = await client.post("/v1/predict", json=req)
                        status = r.status_code
                    except httpx.TransportError:
                        status = 0
                    totals[status] += 1
                    if status == 200:
                        times.append(1000 * (time.monotonic() - t))
                    elif len(failures) < 100:
                        failures.append(req)
                    if proc:
                        rss.append(proc.memory_info().rss)

            t = time.monotonic()
            await asyncio.gather(*(worker() for _ in range(concurrency)))
            elapsed = time.monotonic() - t
        return {
            "statuses": dict(totals),
            "success_fps": len(times) / elapsed,
            "p50_p95_p99_ms": np.percentile(times, [50, 95, 99]).tolist()
            if times
            else None,
            "peak_rss": max(rss, default=None),
            "rss_growth": rss[-1] - rss[0] if rss else None,
            "suspected_leak": len(rss) >= 30
            and all(
                np.median(a) < np.median(b)
                for a, b in zip(np.array_split(rss, 3), np.array_split(rss, 3)[1:])
            )
            and rss[-1] - rss[0] > 32 * 1024**2,
            "failures": failures,
        }

    return asyncio.run(run())
