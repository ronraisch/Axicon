"""One ordered consumer, independent decoder queues, shared inference batches."""

import asyncio
import json
import math
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
from prometheus_client import CollectorRegistry, Gauge, Histogram
from prometheus_client import Counter as PCounter
from tenacity import wait_random_exponential

from . import load
from .engine import Engine
from .observe import span
from .video_io import features, frames, stack_batch
from .video_state import Session


class Runner:
    def __init__(self, c, emit=None):
        self.c, self.v = c, c.video
        self.backoff = wait_random_exponential(multiplier=0.5, min=0.1, max=10)
        self.emit = emit
        self.registry = CollectorRegistry()
        self.stage = Histogram(
            "axicon_stage_seconds", "Processing time", ["stage"], registry=self.registry
        )
        self.track_ids = {}
        self.events = PCounter(
            "axicon_video_frames",
            "Frame and stream events",
            ["stream", "event"],
            registry=self.registry,
        )
        self.values = Gauge(
            "axicon_video_status",
            "Stream gauges",
            ["stream", "measure"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "axicon_video_latency_seconds",
            "Decoded to processed",
            ["stream"],
            registry=self.registry,
        )
        self.batch = Histogram(
            "axicon_batch",
            "Batch size",
            buckets=(1, 2, 4, 8, 16, 32, 64),
            registry=self.registry,
        )
        self.counts = {k: Counter() for k in self.v.streams}
        self.times = {k: deque(maxlen=10000) for k in self.counts}
        self.queues = {k: asyncio.Queue(self.v.buffer) for k in self.counts}
        self.updated = {}
        self.ended = set()
        self.changed = asyncio.Event()
        self.ready = False
        self.sessions = {}
        self.order = deque(
            k
            for i in range(16)
            for k, cam in self.v.streams.items()
            if cam.priority > i
        )
        self.batch_count = 0
        self.rows = 0
        self.started = None
        self.finished = None
        self.source_fps = dict.fromkeys(self.counts)
        self.realtime = {k: None for k in self.counts}

    def count(self, key, event, n=1):
        self.counts[key][event] += n
        self.events.labels(key, event).inc(n)

    def mark(self, key, name, value):
        self.values.labels(key, name).set(value)

    def init(self):
        self.engine = Engine(self.c)
        self.engine.stage = self.stage
        if self.engine.remote:
            self.engine.remote.client.metrics = self.stage
        self.heads = {k: load(path) for k, path in self.v.heads.items()}
        self.fast = (
            Engine(self.c.model_copy(update={"entrypoint": self.v.fast_model}))
            if self.v.fast_model
            else None
        )
        self.sessions = {k: Session(self.c, k, self.engine.model) for k in self.counts}

    async def producer(self, key, pool):
        v = self.v
        loop = asyncio.get_running_loop()
        q = self.queues[key]
        seen = 0
        epoch = 0
        self.mark(key, "active", 0)
        try:
            while True:
                it = frames(self.c, key, epoch)
                previous = None
                # Source time, independent of decoder throughput and inference skips.
                stamps = deque(maxlen=1024)
                self.source_fps[key] = None
                self.mark(key, "source_fps", 0)
                prev_stamp = None
                next_due = None
                sampled = None
                origin = None
                try:
                    while True:
                        f = await loop.run_in_executor(pool, next, it, None)
                        if f is None:
                            if v.mode == "live":
                                raise EOFError
                            if not seen:
                                raise ValueError("no decoded frames")
                            return
                        if not math.isfinite(f.timestamp):
                            self.count(key, "invalid_timestamp")
                            continue
                        if v.mode == "paced":
                            if origin is None:
                                origin = time.monotonic() - f.timestamp
                            await asyncio.sleep(
                                max(0, origin + f.timestamp - time.monotonic())
                            )
                        f.received = self.updated[key] = time.monotonic()
                        self.mark(key, "last_frame_unix", time.time())
                        self.count(key, "decoded")
                        self.mark(key, "active", 1)
                        seen += 1
                        if prev_stamp is not None and f.timestamp <= prev_stamp:
                            self.count(key, "out_of_order")
                        else:
                            if f.estimated_timestamp:
                                self.count(key, "estimated_timestamp")
                            if prev_stamp is not None:
                                f.source_delta = f.timestamp - prev_stamp
                                if f.source_delta > v.reset_seconds:
                                    stamps.clear()
                                    previous = sampled = next_due = None
                                    self.count(key, "timestamp_gap")
                            prev_stamp = f.timestamp
                            stamps.append(f.timestamp)
                            while (
                                len(stamps) > 2 and stamps[0] < f.timestamp - 1 - 1e-8
                            ):
                                stamps.popleft()
                            if len(stamps) > 1:
                                f.fps = (len(stamps) - 1) / (f.timestamp - stamps[0])
                                self.source_fps[key] = f.fps
                            else:
                                self.source_fps[key] = None
                            self.mark(key, "source_fps", self.source_fps[key] or 0)
                            grey = features(f, previous)
                            self.mark(key, "blur", f.blur)
                            self.mark(key, "brightness", f.brightness)
                            self.mark(key, "motion", f.motion)
                            age = (
                                f.timestamp - sampled
                                if sampled is not None
                                else float("inf")
                            )
                            rate = v.fps
                            if v.policy in ("adaptive", "adaptive_motion"):
                                rate = max(
                                    v.min_fps, v.fps * (1 - q.qsize() / v.buffer)
                                )
                            reason = None
                            if (
                                v.deduplicate
                                and previous is not None
                                and f.motion == 0
                                and age < 1 / v.min_fps
                            ):
                                reason = "duplicate"
                            elif (
                                v.policy in ("motion_based", "adaptive_motion")
                                and f.motion < v.motion_threshold
                                and age < 1 / v.min_fps
                            ):
                                reason = "stationary"
                            elif (
                                v.policy
                                in (
                                    "fixed_fps",
                                    "motion_based",
                                    "adaptive",
                                    "adaptive_motion",
                                )
                                and next_due is not None
                                and f.timestamp + 1e-8 < next_due
                            ):
                                reason = "sampled_out"
                            previous = grey
                            if reason:
                                self.count(key, reason)
                            else:
                                sampled = f.timestamp
                                next_due = (
                                    max(f.timestamp, next_due or f.timestamp) + 1 / rate
                                    if next_due is None
                                    or f.timestamp - next_due >= 1 / rate
                                    else next_due + 1 / rate
                                )
                                if v.policy == "latest":
                                    while not q.empty():
                                        q.get_nowait()
                                        self.count(key, "superseded")
                                if v.policy == "deadline" and q.full():
                                    q.get_nowait()
                                    self.count(key, "overflow")
                                await q.put(f)
                                self.changed.set()
                                self.mark(key, "buffer", q.qsize())
                        if v.max_frames and seen >= v.max_frames:
                            return
                except (OSError, EOFError, TimeoutError):
                    self.mark(key, "active", 0)
                    self.count(key, "disconnect")
                    if v.mode != "live":
                        raise
                    if epoch >= v.reconnects:
                        self.count(key, "failed")
                        return
                    epoch += 1
                    self.count(key, "reconnect")
                    await asyncio.sleep(
                        self.backoff(SimpleNamespace(attempt_number=epoch))
                    )
                finally:
                    await loop.run_in_executor(pool, it.close)
        finally:
            self.ended.add(key)
            self.mark(key, "active", 0)
            self.changed.set()

    async def take(self):
        until = None
        while True:
            self.changed.clear()
            keys = [
                k
                for k, q in self.queues.items()
                if k not in self.ended or not q.empty()
            ]
            if not keys:
                return []
            available = [k for k in keys if not self.queues[k].empty()]
            if available:
                if until is None:
                    until = time.monotonic() + self.c.wait_ms / 1000
                if (
                    len(available) >= min(self.c.batch, len(keys))
                    or time.monotonic() >= until
                ):
                    selected = []
                    for _ in range(len(self.order)):
                        k = self.order[0]
                        self.order.rotate(-1)
                        if k in available and k not in selected:
                            selected.append(k)
                        if len(selected) >= self.c.batch:
                            break
                    return [self.queues[k].get_nowait() for k in selected]
            try:
                async with asyncio.timeout(
                    None if until is None else max(0.00001, until - time.monotonic())
                ):
                    await self.changed.wait()
            except TimeoutError:
                pass

    async def synchronized(self):
        heads = {}
        while True:
            for k, q in self.queues.items():
                if k in heads:
                    continue
                while q.empty():
                    self.changed.clear()
                    if k in self.ended:
                        return []
                    await self.changed.wait()
                heads[k] = q.get_nowait()
            latest = max(f.timestamp for f in heads.values())
            lag = [
                k
                for k, f in heads.items()
                if (latest - f.timestamp) * 1000 > self.v.sync_ms + 1e-6
            ]
            if not lag:
                return list(heads.values())
            for k in lag:
                del heads[k]
                self.count(k, "sync_drop")

    def process(self, batch, fast):
        rows = []
        xs = []
        selected = []
        for f in batch:
            k = f.stream
            if (
                self.v.policy == "deadline"
                and (time.monotonic() - f.received) * 1000 > self.v.latency_ms
            ):
                self.count(k, "expired")
                continue
            with span("video.pre"), self.stage.labels("pre").time():
                x, event = self.sessions[k].prepare(f)
            if event:
                rows.append({"stream": k, "event": event})
            if x is None:
                self.count(k, "window_skip")
                continue
            xs.append(x)
            selected.append(f)
        if xs:
            self.batch.observe(len(xs))
            self.batch_count += 1
            engine = self.fast if fast else self.engine
            with span("video.infer"), self.stage.labels("infer").time():
                raw = engine.run(stack_batch(xs))
            for f, pred in zip(selected, raw, strict=True):
                k = f.stream
                with span("video.post"), self.stage.labels("post").time():
                    out, events = self.sessions[k].consume(pred, f, self.heads)
                    if self.c.vision and self.c.vision.verify_below is not None:
                        out = engine.remote.verify(out, f)
                if isinstance(out, dict) and "detections" in out:
                    detections = out["detections"]
                    self.mark(k, "objects", len(detections))
                    current = {d["track_id"] for d in detections if "track_id" in d}
                    prev = self.track_ids.get(k, set())
                    if prev:
                        self.mark(k, "track_retention", len(prev & current) / len(prev))
                    self.track_ids[k] = current
                    scores = [d["score"] for d in detections if "score" in d]
                    if scores:
                        self.mark(k, "confidence", float(np.mean(scores)))
                delay = time.monotonic() - f.received
                self.latency.labels(k).observe(delay)
                self.times[k].append(delay * 1000)
                self.count(k, "inferred")
                if fast:
                    self.count(k, "fast")
                if delay * 1000 > self.v.latency_ms:
                    self.count(k, "late")
                self.rows += 1
                if (
                    self.sessions[k].state is not None
                    and self.sessions[k].count % 30 == 1
                ):
                    try:
                        self.mark(
                            k,
                            "state_bytes",
                            len(json.dumps(self.sessions[k].state).encode()),
                        )
                    except (ValueError, TypeError):
                        pass
                base = self.realtime[k]
                if (
                    base is None
                    or base[0] != f.epoch
                    or (
                        f.source_delta is not None
                        and f.source_delta > self.v.reset_seconds
                    )
                ):
                    self.realtime[k] = (f.epoch, f.timestamp, time.monotonic())
                    self.mark(k, "realtime_factor", 0)
                else:
                    _, first, wall = base
                    self.mark(
                        k,
                        "realtime_factor",
                        (f.timestamp - first) / max(0.000001, time.monotonic() - wall),
                    )
                rows.append(
                    {
                        "stream": k,
                        "index": f.index,
                        "epoch": f.epoch,
                        "timestamp": f.timestamp,
                        "pts": f.pts,
                        "time_base": f.time_base,
                        "delta": f.delta,
                        "source_delta": f.source_delta,
                        "source_fps": f.fps
                        if f.source_delta is not None
                        and f.source_delta <= self.v.reset_seconds
                        else None,
                        "estimated_timestamp": f.estimated_timestamp,
                        "skipped": f.skipped,
                        "origin": f.origin,
                        "original_size": f.original_size,
                        "result": out,
                    }
                )
                rows.extend({"stream": k, "event": e} for e in events)
        return rows

    async def send(self, rows):
        for row in rows:
            row["version"] = self.c.version
            if self.emit:
                with span("video.publish"), self.stage.labels("publish").time():
                    await self.emit(row)

    async def run(self):
        await asyncio.to_thread(self.init)
        self.started = time.monotonic()
        for key in self.counts:
            self.mark(key, "last_frame_unix", time.time())
        self.ready = True
        pools = {k: ThreadPoolExecutor(1) for k in self.queues}
        try:
            async with asyncio.TaskGroup() as group:
                tasks = [
                    group.create_task(self.producer(k, pools[k])) for k in self.queues
                ]
                while True:
                    batch = await (
                        self.synchronized()
                        if self.v.sync_ms is not None
                        else self.take()
                    )
                    if not batch:
                        break
                    for f in batch:
                        self.mark(f.stream, "buffer", self.queues[f.stream].qsize())
                    fast = self.fast is not None and any(
                        q.qsize() >= self.v.buffer * 0.75 for q in self.queues.values()
                    )
                    job = asyncio.create_task(
                        asyncio.to_thread(self.process, batch, fast)
                    )
                    try:
                        rows = await asyncio.shield(job)
                    except asyncio.CancelledError:
                        await job
                        raise
                    await self.send(rows)
                for t in tasks:
                    t.cancel()
            for key, s in self.sessions.items():
                event = await asyncio.to_thread(s.events.flush)
                if event:
                    await self.send([{"stream": key, "event": event}])
            self.finished = time.monotonic()
            return self.summary()
        finally:
            self.ready = False
            if self.c.vision:
                self.engine.close()
            for pool in pools.values():
                pool.shutdown(wait=False)
            for s in self.sessions.values():
                s.save()

    def summary(self):
        elapsed = (self.finished or time.monotonic()) - self.started
        return {
            "seconds": elapsed,
            "frames": self.rows,
            "fps": self.rows / elapsed,
            "mean_batch": self.rows / max(1, self.batch_count),
            "streams": {
                k: {
                    "counts": dict(self.counts[k]),
                    "source_fps": self.source_fps[k],
                    "p95_ms": float(np.percentile(tuple(t), 95)) if t else None,
                    "stale": time.monotonic() - self.updated.get(k, self.started)
                    > self.v.stale_seconds,
                }
                for k, t in self.times.items()
            },
        }
