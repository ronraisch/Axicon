"""CLI and service entry points."""

import asyncio
import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import yaml

from .video_io import resolve
from .video_runtime import Runner


@asynccontextmanager
async def sink(target):
    async with AsyncExitStack() as stack:
        if not target:
            yield None
            return
        target = resolve(target)
        if target.startswith(("http://", "https://")):
            import httpx
            from tenacity import (
                retry,
                retry_if_exception_type,
                stop_after_attempt,
                wait_random_exponential,
            )

            client = await stack.enter_async_context(httpx.AsyncClient(timeout=10))

            @retry(
                stop=stop_after_attempt(3),
                wait=wait_random_exponential(max=4),
                retry=retry_if_exception_type(httpx.TransportError),
                reraise=True,
            )
            async def emit(row):
                response = await client.post(target, json=row)
                response.raise_for_status()
        elif target.startswith("rabbit:"):
            import aio_pika as aq

            conn = await stack.enter_async_context(
                await aq.connect_robust(os.environ["AMQP_URL"])
            )
            channel = await conn.channel(publisher_confirms=True, on_return_raises=True)
            queue = target[7:]
            await channel.get_queue(queue)

            async def emit(row):
                await channel.default_exchange.publish(
                    aq.Message(
                        json.dumps(row, allow_nan=False).encode(),
                        content_type="application/json",
                        delivery_mode=2,
                    ),
                    queue,
                    mandatory=True,
                    timeout=10,
                )
        else:
            from anyio import open_file

            file = await stack.enter_async_context(
                await open_file(target, "x", encoding="utf8")
            )

            async def emit(row):
                await file.write(json.dumps(row, allow_nan=False) + "\n")

        yield emit


async def execute(c, output):
    async with sink(output or c.video.sink) as emit:
        print(json.dumps(await Runner(c, emit).run(), indent=2))


def video_app(c):
    from fastapi import FastAPI, Response
    from fastapi.responses import HTMLResponse
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

    runner = Runner(c)

    @asynccontextmanager
    async def lifespan(app):
        async with sink(c.video.sink) as emit:
            runner.emit = emit
            job = asyncio.create_task(runner.run())
            app.state.job = job
            try:
                yield
            finally:
                if not job.done():
                    job.cancel()
                await asyncio.gather(job, return_exceptions=True)

    app = FastAPI(lifespan=lifespan)
    from .dashboard import mount

    mount(app, c, runner)

    @app.get("/live")
    async def live():
        job = app.state.job
        return Response(
            status_code=503
            if job.done() and (job.exception() or c.video.mode == "live")
            else 200
        )

    @app.get("/ready")
    async def ready():
        return Response(status_code=200 if runner.ready else 503)

    @app.get("/metrics")
    async def metrics():
        return Response(
            generate_latest(runner.registry), media_type=CONTENT_TYPE_LATEST
        )

    @app.get("/status")
    async def status():
        return {
            "running": runner.ready,
            "summary": runner.summary() if runner.started else None,
        }

    @app.get("/", response_class=HTMLResponse)
    async def home():
        return """<!doctype html><meta charset=utf-8><title>Axicon live</title>
<style>body{font:16px system-ui;background:#0b2131;color:#dbf4fa;margin:5%}strong{color:#77e8c4}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:14px;border-bottom:1px solid #34536a}</style>
<h1>Axicon · Video</h1><strong id="headline">Connecting…</strong>
<table><thead><tr><th>Camera<th>Source FPS<th>Decoded<th>Inferred<th>P95 ms<th>Late<th>Reconnects<th>Health</thead><tbody id="rows"></tbody></table>
<script>async function refresh(){try{let {running,summary:s}=await(await fetch('/status')).json();if(!s)return;
headline.textContent=(running?'Running':'Stopped')+' · '+s.fps.toFixed(1)+' FPS · batch '+s.mean_batch.toFixed(1);
rows.replaceChildren();for(let [k,v] of Object.entries(s.streams)){let r=rows.insertRow(),a=v.counts;
for(let x of [k,v.source_fps?.toFixed(1)??'—',a.decoded||0,a.inferred||0,v.p95_ms?.toFixed(1)??'—',a.late||0,a.reconnect||0,a.failed?'failed':v.stale?'stale':running?'active':'stopped'])r.insertCell().textContent=x}
}catch{headline.textContent='Connection lost'}} refresh();setInterval(refresh,1500)</script>"""

    return app


def command(c, a):
    if not c.video:
        raise ValueError("missing video section")
    if a.cmd == "video":
        return asyncio.run(execute(c, a.output))
    if a.cmd == "optimize-video":
        from .video_tune import Search, optimize_video

        s = (
            Search.model_validate(yaml.safe_load(Path(a.search).read_text()))
            if a.search
            else Search()
        )
        return asyncio.run(optimize_video(c, s, a.output))
    if a.cmd == "validate":
        from .video_tune import Search, reference

        if c.video.mode == "live":
            raise ValueError("validate a copy with recorded inputs")
        rows = asyncio.run(reference(c, Search(frames=max(8, c.video.window))))
        if not all(rows.values()):
            raise ValueError("empty stream")
        print("Video replay OK")
        return
    import uvicorn

    uvicorn.run(video_app(c), host=a.host, port=8080)
