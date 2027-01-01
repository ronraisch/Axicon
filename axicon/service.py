import asyncio
import json
import logging
import os
import time
from collections import deque
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import ValidationError

from . import Request
from .engine import Engine
from .observe import span
from .pixels import Pixels
from .fetch import FetchError


class Runtime:
    def __init__(self, c):
        self.c = c
        self.recent = deque(maxlen=256)
        self.queue = asyncio.Queue(c.capacity)
        self.slots = asyncio.Semaphore(c.capacity)
        self.registry = CollectorRegistry()
        self.stage = Histogram(
            "axicon_stage_seconds", "Processing time", ["stage"], registry=self.registry
        )
        self.count = Counter(
            "axicon_requests",
            "Completed requests",
            ["transport", "status"],
            registry=self.registry,
        )
        self.busy = Gauge("axicon_inflight", "Active requests", registry=self.registry)
        self.batch = Histogram(
            "axicon_batch",
            "Inference batch size",
            buckets=(1, 2, 4, 8, 16, 32, 64),
            registry=self.registry,
        )
        self.ready = False
        self.connection = None
        self.processing = set()

    async def batches(self):
        while True:
            items = [await self.queue.get()]
            try:
                async with asyncio.timeout(self.c.wait_ms / 1000):
                    while len(items) < self.c.batch:
                        items.append(await self.queue.get())
            except TimeoutError:
                pass
            self.batch.observe(len(items))
            import numpy as np

            try:
                with self.stage.labels("infer").time(), span("infer"):
                    results = await asyncio.to_thread(
                        lambda: self.engine.run(
                            [x for x, _ in items]
                            if self.c.native or self.c.engine in ("vllm", "openai")
                            else np.stack([x for x, _ in items])
                        )
                    )
                for (_, future), result in zip(items, results, strict=True):
                    if not future.done():
                        future.set_result(result)
            except Exception as exc:
                for _, future in items:
                    if not future.done():
                        future.set_exception(exc)

    async def predict(self, r, transport):
        c = self.c
        status = "error"
        code = 503
        started = last = time.perf_counter()
        step = "Validation"
        spans = {}

        def advance(name):
            nonlocal step, last
            now = time.perf_counter()
            spans[step] = round((now - last) * 1000, 3)
            step, last = name, now

        try:
            if (
                r.model_version != c.version
                or r.source not in c.sources
                or (r.window.height, r.window.width) != c.size
            ):
                raise HTTPException(422, "unsupported input")
            remote = c.engine in ("vllm", "openai")
            if r.question and (
                not remote
                or c.vision.task not in ("vqa", "visual_comparison", "grounding")
            ):
                raise HTTPException(422, "question not allowed")
            if (
                remote
                and c.vision.task in ("vqa", "grounding", "visual_verification")
                and not (r.question or c.vision.prompt)
            ):
                raise HTTPException(422, "missing question")
            protocol = c.native.protocol if c.native else None
            if bool(r.prompt) != (protocol == "prompt") or bool(r.pair) != bool(
                (c.native and c.native.task == "dense")
                or (remote and c.vision.task == "visual_comparison")
            ):
                raise HTTPException(422, "prompt or image pair incompatible with task")
            if r.pair and (
                r.pair.source not in c.sources
                or (r.pair.window.height, r.pair.window.width) != c.size
            ):
                raise HTTPException(422, "invalid second image")
            if r.prompt:
                coords = list(r.prompt.points)
                if r.prompt.box:
                    coords.extend([r.prompt.box[:2], r.prompt.box[2:]])
                if any(
                    not (0 <= x < c.size[1] and 0 <= y < c.size[0]) for x, y in coords
                ):
                    raise HTTPException(422, "prompt outside tile")
            if transport == "http" and self.slots.locked():
                raise HTTPException(429, "busy")
            advance("Admission")
            async with self.slots:
                with (
                    self.busy.track_inprogress(),
                    self.stage.labels("total").time(),
                    span("total"),
                ):
                    advance("Image streamer")
                    with self.stage.labels("fetch").time(), span("fetch"):
                        second = None
                        if r.pair:
                            other = r.model_copy(
                                update={
                                    **r.pair.model_dump(exclude={"window"}),
                                    "window": r.pair.window,
                                    "pair": None,
                                }
                            )
                            tile, second = await asyncio.wait_for(
                                asyncio.gather(
                                    self.pixels.read(r), self.pixels.read(other)
                                ),
                                c.timeout,
                            )
                        else:
                            tile = await asyncio.wait_for(
                                self.pixels.read(r), c.timeout
                            )
                    advance("Preprocessing")
                    with self.stage.labels("pre").time(), span("pre"):
                        x = await asyncio.to_thread(self.engine.model.preprocess, tile)
                        if remote:
                            x = (
                                [x]
                                + (
                                    [self.engine.model.preprocess(second)]
                                    if second
                                    else []
                                ),
                                r.question,
                            )
                        if c.native:
                            x = (
                                x,
                                r.prompt,
                                self.engine.model.preprocess(second)
                                if second
                                else None,
                            )
                    advance("Queue + inference")
                    f = asyncio.get_running_loop().create_future()
                    await self.queue.put((x, f))
                    with (
                        self.stage.labels("queue_and_infer").time(),
                        span("queue_and_infer"),
                    ):
                        out = await asyncio.wait_for(f, c.timeout)
                    advance("Postprocessing")
                    with self.stage.labels("post").time(), span("post"):
                        result = await asyncio.to_thread(
                            self.engine.model.postprocess, out, tile
                        )
                    if c.vision and not remote:
                        advance("VLM verification")
                        result = await asyncio.wait_for(
                            asyncio.to_thread(self.engine.remote.verify, result, tile),
                            c.timeout,
                        )
                    json.dumps(result, allow_nan=False)
                    status = "ok"
                    code = 200
                    return {
                        **result,
                        "request_id": r.request_id,
                        "job_id": r.job_id,
                        "model_version": c.version,
                        "revision": r.revision,
                        "status": "ok",
                        "frame": "tile_pixels",
                        "schema": 1,
                    }
        except HTTPException as exc:
            code = exc.status_code
            raise
        except FetchError as exc:
            code = 504 if exc.reason == "deadline" else (503 if exc.retryable else 502)
            raise HTTPException(
                code,
                dict(stage="fetch", reason=exc.reason, retryable=exc.retryable),
            ) from None
        except TimeoutError:
            code = 504
            raise HTTPException(504, "timeout") from None
        except Exception:
            if c.vision:
                code = 502
                raise HTTPException(502, "vision inference failed") from None
            logging.exception("prediction failed")
            raise HTTPException(503, "prediction failed") from None
        finally:
            failed = step if status != "ok" else None
            advance("Done")
            self.recent.append(
                {
                    "time": int(time.time() * 1000),
                    "id": r.request_id,
                    "transport": transport,
                    "code": code,
                    "failed": failed,
                    "ms": round((last - started) * 1000, 3),
                    "spans": spans,
                }
            )
            self.count.labels(transport, status).inc()

    async def consume(self, msg):
        task = asyncio.current_task()
        self.processing.add(task)
        try:
            await self.handle(msg)
        finally:
            self.processing.discard(task)

    async def handle(self, msg):
        import aio_pika as aq

        try:
            r = Request.model_validate_json(msg.body)
        except ValidationError:
            return await msg.reject(requeue=False)
        try:
            result = await self.predict(r, "rabbit")
        except HTTPException as e:
            if e.status_code == 422:
                return await msg.reject(requeue=False)
            result = dict(
                request_id=r.request_id,
                job_id=r.job_id,
                model_version=r.model_version,
                status="error",
                code=e.status_code,
                detail=e.detail,
            )
        try:
            with self.stage.labels("publish").time(), span("publish"):
                await self.channel.default_exchange.publish(
                    aq.Message(
                        json.dumps(result).encode(),
                        delivery_mode=aq.DeliveryMode.PERSISTENT,
                        correlation_id=r.request_id,
                        content_type="application/json",
                    ),
                    self.c.amqp[1],
                    mandatory=True,
                    timeout=self.c.timeout,
                )
        except Exception:
            await asyncio.sleep(1)
            await msg.nack(requeue=True)
            raise
        await msg.ack()

    @asynccontextmanager
    async def lifespan(self, app):
        self.engine = Engine(self.c)
        self.engine.stage = self.stage
        self.engine.warm()
        self.pixels = Pixels(self.c, self.registry)
        tasks = [
            asyncio.create_task(self.batches())
            for _ in range(
                self.c.capacity if self.c.engine in ("triton", "vllm", "openai") else 1
            )
        ]
        tag = None
        try:
            if self.c.amqp:
                import aio_pika as aq

                self.connection = await aq.connect_robust(os.environ["AMQP_URL"])
                self.channel = await self.connection.channel(
                    publisher_confirms=True, on_return_raises=True
                )
                await self.channel.set_qos(prefetch_count=self.c.capacity)
                q = await self.channel.get_queue(self.c.amqp[0])
                await self.channel.get_queue(self.c.amqp[1])
                tag = await q.consume(self.consume)
            self.ready = True
            yield
        finally:
            self.ready = False
            if tag:
                await q.cancel(tag)
                if self.processing:
                    _, pending = await asyncio.wait(self.processing.copy(), timeout=60)
                    for active in pending:
                        active.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
            if self.connection:
                await self.connection.close()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await self.pixels.close()
            await asyncio.to_thread(self.engine.close)


def create_app(c):
    rt = Runtime(c)
    app = FastAPI(lifespan=rt.lifespan)
    from .dashboard import mount

    mount(app, c, rt)

    @app.get("/ready")
    def ready():
        return Response(
            status_code=200
            if rt.ready and (not rt.connection or rt.connection.connected.is_set())
            else 503
        )

    @app.get("/live")
    def live():
        return {"alive": True}

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(rt.registry), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/predict")
    async def predict(body: Request):
        return await rt.predict(body, "http")

    return app
