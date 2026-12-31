"""Bounded peer snapshots via a headless Service. No Kubernetes API credentials."""

import asyncio
import os
import socket
import ssl
import time
from collections import deque
from contextlib import asynccontextmanager, nullcontext
from math import ceil
from statistics import median

import httpx
from fastapi import Depends, FastAPI, HTTPException, Response

WINDOW = 30


class Window:
    def __init__(self):
        self.bins = deque(maxlen=WINDOW + 2)
        self.records = deque(maxlen=256)
        self.current = deque(maxlen=256)

    def add(self, event):
        sec = event["time"] // 1000
        if not self.bins or self.bins[-1][0] != sec:
            self.records.extend(self.current)
            self.current.clear()
            self.bins.append((sec, [0, 0], deque(maxlen=512)))
        _, counts, durations = self.bins[-1]
        counts[int(bool(event["failed"]))] += 1
        if not event["failed"]:
            durations.append(event["ms"])
        self.current.append(event)

    def snapshot(self, c, worker, end):
        ok = [0] * WINDOW
        failed = [0] * WINDOW
        durations = []
        for sec, counts, latencies in self.bins:
            i = sec - end + WINDOW
            if 0 <= i < WINDOW:
                ok[i], failed[i] = counts
                durations.extend(latencies)
        durations.sort()
        p95 = durations[ceil(0.95 * len(durations)) - 1] if durations else None
        ready = worker.ready
        if c.video:
            if worker.started and any(
                s["stale"] for s in worker.summary()["streams"].values()
            ):
                ready = False
        elif worker.connection and not worker.connection.connected.is_set():
            ready = False
        return {
            "name": os.environ["HOSTNAME"],
            "component": c.name,
            "version": c.version,
            "ready": ready,
            "ok": ok,
            "failed": failed,
            "p95": p95,
            "samples": len(durations),
            "rows": [
                r
                for r in (*self.records, *self.current)
                if (end - WINDOW) * 1000 <= r["time"] < end * 1000
            ][-256:],
        }


def compare(pods):
    for p in pods:
        p["n"] = sum(p["ok"]) + sum(p["failed"])
        p["error"] = sum(p["failed"]) / max(1, p["n"])
    for p in pods:
        p["alerts"] = []
        if not p["ready"]:
            p["alerts"].append("Not ready")
            continue
        peers = [
            q
            for q in pods
            if q is not p
            and q["version"] == p["version"]
            and q["ready"]
            and q["n"] >= 20
        ]
        p["compared"] = len(peers) >= 2 and p["n"] >= 20
        if not p["compared"]:
            continue
        rate = median(q["error"] for q in peers)
        if (
            sum(p["failed"]) >= 3
            and p["error"] >= rate + 0.05
            and p["error"] >= 2 * rate
        ):
            p["alerts"].append(f"Errors {p['error']:.1%} vs {rate:.1%} peer median")
        times = [q["p95"] for q in peers if q["samples"] >= 20]
        if len(times) >= 2 and p["samples"] >= 20:
            base = median(times)
            mad = median(abs(t - base) for t in times)
            if p["p95"] >= 2 * base and p["p95"] - base >= max(20, 4 * mad):
                p["alerts"].append(
                    f"P95 {p['p95']:.1f} ms vs {base:.1f} ms peer median"
                )
    return sorted(pods, key=lambda p: (not p["alerts"], p["name"]))


async def discover(host):
    addresses = await asyncio.get_running_loop().getaddrinfo(
        host, 8443, type=socket.SOCK_STREAM
    )
    return sorted({a[4][0] for a in addresses})


async def collect(c):
    host = os.environ["AXICON_LIVE_DNS"]
    end = int(time.time())
    addresses = await asyncio.wait_for(discover(host), 2)
    if not addresses:
        raise OSError("No peers")
    ca = ssl.create_default_context(cafile=os.environ["AXICON_LIVE_CA"])
    auth = (os.environ["AXICON_DASH_USER"], os.environ["AXICON_DASH_PASSWORD"])
    async with httpx.AsyncClient(
        verify=ca,
        auth=auth,
        trust_env=False,
        timeout=1.5,
        limits=httpx.Limits(max_connections=16),
    ) as client:

        async def get(ip):
            addr = f"[{ip}]" if ":" in ip else ip
            try:
                r = await client.get(
                    f"https://{addr}:8443/snapshot",
                    params={"end": end},
                    extensions={"sni_hostname": host},
                )
                r.raise_for_status()
                d = r.json()
                if d["component"] == c.name:
                    return d
            except (httpx.HTTPError, ValueError, KeyError):
                pass
            return None

        snapshots = await asyncio.gather(*(get(ip) for ip in addresses))
    pods = {p["name"]: p for p in snapshots if p}
    expected = max(len(addresses), int(os.getenv("AXICON_LIVE_EXPECTED", "1")))
    if not pods:
        raise OSError("No snapshots")
    return {
        "component": c.name,
        "start": (end - WINDOW) * 1000,
        "end": end * 1000,
        "width": 1000,
        "pods": compare(list(pods.values())),
        "expected": expected,
        "missing": max(0, expected - len(pods)),
        "target": c.video.latency_ms if c.video else c.p95_ms,
    }


def mount(app, c, worker, check):
    import uvicorn

    worker.live_window = Window()
    internal = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)

    @internal.get("/snapshot", dependencies=[Depends(check)])
    async def snapshot(end: int):
        if abs(time.time() - end) > 10:
            raise HTTPException(422)
        return worker.live_window.snapshot(c, worker, end)

    class PeerServer(uvicorn.Server):
        def capture_signals(self):
            return nullcontext()

    original = app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(application):
        async with original(application) as state:
            path = os.environ["AXICON_LIVE_CERT"]
            server = PeerServer(
                uvicorn.Config(
                    internal,
                    host=os.getenv("AXICON_LIVE_BIND", "0.0.0.0"),
                    port=8443,
                    ssl_certfile=path + "/tls.crt",
                    ssl_keyfile=path + "/tls.key",
                    log_config=None,
                    access_log=False,
                    lifespan="off",
                )
            )
            task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    if task.done():
                        await task
                        raise RuntimeError("Peer server failed")
                    await asyncio.sleep(0.02)
                yield state
            finally:
                server.should_exit = True
                await task

    app.router.lifespan_context = lifespan
    lock = asyncio.Lock()
    cached = None

    @app.get("/dashboard/fleet", dependencies=[Depends(check)], include_in_schema=False)
    async def fleet(response: Response):
        nonlocal cached
        response.headers["Cache-Control"] = "no-store"
        async with lock:
            if cached and time.time() * 1000 - cached["end"] < 1000:
                return cached
            try:
                cached = await asyncio.wait_for(collect(c), 4)
            except (OSError, TimeoutError, KeyError, ValueError) as e:
                raise HTTPException(
                    503,
                    "Fleet unavailable. Check DNS, service certificates and peer connectivity.",
                ) from e
            return cached
