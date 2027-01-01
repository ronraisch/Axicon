"""Optional source router for already running, immutable model services."""

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import AnyHttpUrl, Field, TypeAdapter

from . import Request, Strict


class Target(Strict):
    url: AnyHttpUrl
    version: str = Field(min_length=1)


def router(path, transport=None):
    config = Path(path)
    schema = TypeAdapter(dict[str, Target])
    active = {}
    last = None
    checked = -float("inf")
    stale = False
    lock = asyncio.Lock()

    async def refresh(app):
        nonlocal active, last, checked, stale
        if active and lock.locked():
            return
        async with lock:
            if time.monotonic() - checked < 1:
                return
            checked = time.monotonic()
            try:
                data = config.read_bytes()
                if data != last:
                    candidate = schema.validate_json(data)
                    if not candidate:
                        raise ValueError("empty")
                    for t in candidate.values():
                        if t.url.username or t.url.password:
                            raise ValueError("credentials")
                        if t.url.query or t.url.fragment:
                            raise ValueError("base url required")
                    checks = await asyncio.gather(
                        *(
                            app.state.client.get(
                                str(t.url).rstrip("/") + "/ready", timeout=2
                            )
                            for t in candidate.values()
                        )
                    )
                    if not all(r.status_code == 200 for r in checks):
                        raise ValueError("unready")
                    active, last = candidate, data
                stale = False
            except (OSError, ValueError, httpx.HTTPError):
                stale = True

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            transport=transport, trust_env=False, timeout=60
        ) as client:
            app.state.client = client
            await refresh(app)
            yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/ready")
    async def ready():
        await refresh(app)
        if not active:
            raise HTTPException(503)
        return dict(stale=stale, versions={k: t.version for k, t in active.items()})

    @app.post("/v1/predict")
    async def predict(body: Request):
        from fastapi import Response

        await refresh(app)
        if not active:
            raise HTTPException(503)
        target = active.get(body.source)
        if not target or body.model_version not in ("active", target.version):
            raise HTTPException(422, "unknown source or pinned version")
        payload = body.model_dump(by_alias=True, mode="json")
        payload["model_version"] = target.version
        try:
            r = await app.state.client.post(
                str(target.url).rstrip("/") + "/v1/predict", json=payload
            )
        except httpx.HTTPError:
            raise HTTPException(502, "upstream unavailable") from None
        return Response(
            content=r.content, status_code=r.status_code, media_type="application/json"
        )

    return app
