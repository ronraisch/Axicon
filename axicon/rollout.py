"""Single-process HTTP rollout proxy. Only trusted, operator-configured upstreams."""

import asyncio
import hashlib
from collections import deque
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException

from . import Request
from .observe import Monitor


def gateway(
    stable,
    candidate,
    percent=0,
    shadow=10,
    timeout=5,
    window=50,
    max_errors=0.05,
    max_disagreement=1,
    transport=None,
    candidate_version=None,
):
    if not (
        0 <= percent <= 100
        and 0 <= shadow <= 100
        and window >= 1
        and 0 <= max_errors <= 1
        and 0 <= max_disagreement <= 1
    ):
        raise ValueError("invalid policy")
    monitor = Monitor()
    history = deque(maxlen=window)
    tasks = set()
    rollback = None
    failures = deque(maxlen=100)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            timeout=timeout, transport=transport, trust_env=False
        ) as client:
            app.state.client = client
            yield
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    app = FastAPI(lifespan=lifespan)

    async def call(url, body):
        r = await app.state.client.post(url.rstrip("/") + "/v1/predict", json=body)
        r.raise_for_status()
        out = r.json()
        if (
            not isinstance(out, dict)
            or out.get("status") != "ok"
            or out.get("request_id") != body["request_id"]
        ):
            raise ValueError("invalid reply")
        return out

    def observe(body, base, other):
        nonlocal rollback
        key = body["request_id"]
        if other is None:
            failures.append(body)
        monitor.add(key, base, other)
        monitor.rows[key]["source"] = body["source"]
        history.append((other is None, monitor.rows[key].get("disagree", False)))
        if len(history) == window:
            errors, diff = zip(*history)
            if sum(errors) / window > max_errors:
                rollback = "candidate errors"
            elif sum(diff) / window > max_disagreement:
                rollback = "candidate disagreement"

    async def trial(body, base):
        try:
            other = await call(
                candidate,
                {**body, "model_version": candidate_version or body["model_version"]},
            )
        except (ValueError, httpx.HTTPError):
            other = None
        observe(body, base, other)
        return other

    @app.post("/v1/predict")
    async def route(r: Request):
        body = r.model_dump(by_alias=True)
        key = r.request_id
        bucket = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 10000
        try:
            base = await call(stable, body)
        except (ValueError, httpx.HTTPError):
            failures.append(body)
            raise HTTPException(502, "stable unavailable") from None
        monitor.add(key, base)
        monitor.rows[key]["source"] = body["source"]
        if rollback is None and bucket < percent * 100:
            other = await trial(body, base)
            if other is not None and rollback is None:
                monitor.add(key, other, base)
                return other
        elif rollback is None and bucket < (shadow + percent) * 100 and len(tasks) < 16:
            task = asyncio.create_task(trial(body, base))
            tasks.add(task)
            task.add_done_callback(tasks.discard)

        return base

    @app.post("/labels/{request_id}")
    async def label(request_id: str, class_id: int):
        try:
            monitor.label(request_id, class_id)
        except KeyError:
            raise HTTPException(404, "unknown or expired classification") from None
        return {"ok": True}

    @app.get("/status")
    async def status():
        return {
            "quality": monitor.summary(),
            "rollback": rollback,
            "canary": 0 if rollback else percent,
            "tested": len(history),
            "failed": len(failures),
        }

    @app.get("/observations")
    async def observations():
        return dict(monitor.rows)

    @app.get("/review")
    async def review():
        from .desk import learn

        return learn(monitor.rows, 50)

    @app.get("/failures")
    async def failed():
        return list(failures)

    return app
