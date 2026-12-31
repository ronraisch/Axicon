"""Metadata-preserving HTTP crop reads. One deadline and call budget per parent."""

import asyncio
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import os
from tenacity import wait_random_exponential
from types import SimpleNamespace
import time
import httpx
import numpy as np
from prometheus_client import Counter, Gauge
from . import FetchPolicy, Tile, Window


class FetchError(ValueError):
    def __init__(self, reason, retryable=False):
        self.reason = reason
        self.retryable = retryable
        super().__init__(reason)


def children(w):
    def parts(start, n):
        if n == 1:
            return [(start, 1)]
        half = n // 2
        return [(start, half), (start + half, n - half)]

    for y, h in parts(w.y, w.height):
        for x, width in parts(w.x, w.width):
            yield Window(x=x, y=y, width=width, height=h)


def retry_delay(header, attempt):
    if header:
        try:
            return max(0, int(header))
        except ValueError:
            try:
                return max(0, parsedate_to_datetime(header).timestamp() - time.time())
            except (ValueError, TypeError, OverflowError):
                pass
    return wait_random_exponential(multiplier=0.15, min=0.05, max=3)(
        SimpleNamespace(attempt_number=attempt + 1)
    )


@dataclass
class Stats:
    calls: int = 0
    splits: int = 0
    largest_success: int = 0
    smallest_failure: int | None = None
    ambiguous: bool = False
    ambiguous_min: int | None = None


class Fetcher:
    def __init__(self, c, registry=None):
        self.c = c
        self.events = Counter(
            "axicon_pixel_events",
            "HTTP crop activity",
            ["source", "event"],
            registry=registry,
        )
        self.cooldown = {}
        self.active = Gauge(
            "axicon_pixel_inflight",
            "Outstanding HTTP reads",
            ["source"],
            registry=registry,
        )
        self.limits = {
            name: asyncio.Semaphore(c.fetch.get(name, FetchPolicy()).max_concurrency)
            for name in c.sources
        }

    async def read(self, client, r, stats=None):
        policy = self.c.fetch.get(r.source, FetchPolicy())
        stats = stats or Stats()
        root = r.window
        output = None
        # At most max_concurrency workers per parent. Never await a child
        # while holding an HTTP slot. The stack only stores pending windows.
        pending = asyncio.LifoQueue()
        failed = False

        def event(kind):
            self.events.labels(r.source, kind).inc()

        async def visit(w, depth, ambiguous):
            nonlocal output
            area = w.width * w.height
            reason = "threshold"
            if not policy.split_at_pixels or area < policy.split_at_pixels:
                if stats.smallest_failure is None or area < stats.smallest_failure:
                    part, reason = await self.attempt(
                        client, r, w, policy, stats, event
                    )
                    if part is not None:
                        stats.largest_success = max(stats.largest_success, area)
                        if depth == 0:
                            return part
                        y = w.y - root.y
                        x = w.x - root.x
                        region = np.s_[y : y + w.height, x : x + w.width]
                        output.pixels[(slice(None), *region)] = part.pixels
                        output.valid[region] = part.valid
                        return
                    if reason == "ambiguous":
                        stats.ambiguous = True
                        stats.ambiguous_min = min(stats.ambiguous_min or area, area)
                        if ambiguous >= policy.ambiguous_depth or area == 1:
                            raise FetchError("upstream_unavailable", True)
                        ambiguous += 1
                    else:
                        stats.smallest_failure = min(
                            stats.smallest_failure or area, area
                        )
                else:
                    reason = "observed_limit"
            if depth >= policy.max_depth or area == 1:
                raise FetchError("split_limit", reason == "ambiguous")
            if output is None:
                output = Tile(
                    np.empty(
                        (len(self.c.bands), root.height, root.width), self.c.dtype
                    ),
                    np.empty((root.height, root.width), bool),
                )
            stats.splits += 1
            event("split_" + reason)
            pieces = list(children(w))
            if reason == "ambiguous":
                # Confirm the endpoint can recover before scheduling the siblings.
                await visit(pieces.pop(0), depth + 1, ambiguous)
                stats.smallest_failure = min(stats.smallest_failure or area, area)
            for child in reversed(pieces):
                pending.put_nowait((child, depth + 1, ambiguous))
            return output

        async def worker():
            nonlocal failed
            while not failed:
                args = await pending.get()
                try:
                    await visit(*args)
                except Exception:
                    failed = True
                    raise
                finally:
                    pending.task_done()

        try:
            async with asyncio.timeout(self.c.timeout):
                result = await visit(root, 0, 0)
                if pending.empty():
                    return result
                try:
                    async with asyncio.TaskGroup() as group:
                        tasks = [
                            group.create_task(worker())
                            for _ in range(
                                min(policy.max_concurrency, policy.max_requests)
                            )
                        ]
                        await pending.join()
                        for task in tasks:
                            task.cancel()
                except* FetchError as errors:
                    raise errors.exceptions[0] from None
                return result
        except TimeoutError:
            event("deadline")
            raise FetchError("deadline", True) from None
        except FetchError as exc:
            event("failed_" + exc.reason)
            raise

    async def attempt(self, client, r, w, policy, stats, event):
        for i in range(policy.retries + 1):
            while True:
                wait = self.cooldown.get(r.source, 0) - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                async with self.limits[r.source]:
                    if (
                        stats.smallest_failure is not None
                        and w.width * w.height >= stats.smallest_failure
                    ):
                        return None, "observed_limit"
                    wait = self.cooldown.get(r.source, 0) - time.monotonic()
                    if wait > 0:
                        # Do not consume an attempt while another request is cooling down.
                        continue
                    if stats.calls >= policy.max_requests:
                        raise FetchError("request_budget")
                    stats.calls += 1
                    event("request")
                    delay = None
                    try:
                        async with asyncio.timeout(policy.attempt_seconds):
                            with self.active.labels(r.source).track_inprogress():
                                return await self.single(client, r, w, policy), None
                    except httpx.HTTPStatusError as exc:
                        code = exc.response.status_code
                        event(f"http_{code}")
                        if code in (401, 403, 404):
                            raise FetchError(f"http_{code}") from None
                        if code == 429 or (
                            code == 503
                            and (
                                code not in policy.size_statuses
                                or "Retry-After" in exc.response.headers
                            )
                        ):
                            delay = retry_delay(
                                exc.response.headers.get("Retry-After"), i
                            )
                            self.cooldown[r.source] = max(
                                self.cooldown.get(r.source, 0), time.monotonic() + delay
                            )
                        elif code in policy.size_statuses:
                            return None, "size"
                        elif code in (500, 502, 504):
                            return None, "ambiguous"
                        elif code != 408:
                            raise FetchError(f"http_{code}") from None
                    except (
                        httpx.RemoteProtocolError,
                        httpx.ReadError,
                        httpx.ReadTimeout,
                        TimeoutError,
                    ):
                        return None, "ambiguous"
                    except httpx.TransportError:
                        pass
                    break
            if i == policy.retries:
                raise FetchError("upstream_unavailable", True)
            event("retry")
            await asyncio.sleep(delay if delay is not None else retry_delay(None, i))

    async def single(self, client, r, w, policy):
        c = self.c
        headers = {"Accept-Encoding": "identity"}
        if token := os.getenv("AXICON_TOKEN_" + r.source.upper()):
            headers["Authorization"] = "Bearer " + token
        shape = (len(c.bands), w.height, w.width)
        dtype = np.dtype(c.dtype).newbyteorder("<")
        n = len(c.bands) * w.height * w.width * dtype.itemsize
        payload = dict(
            image_id=r.image_id,
            revision=r.revision,
            window=w.model_dump(),
            bands=c.bands,
        )
        async with client.stream(
            "POST",
            c.sources[r.source],
            json=payload,
            headers=headers,
            timeout=policy.attempt_seconds,
        ) as resp:
            resp.raise_for_status()
            if resp.headers.get("X-Revision") != r.revision:
                raise FetchError("revision_mismatch")
            fmt = resp.headers.get("X-Mask", "none")
            if fmt not in ("none", "u8"):
                raise FetchError("unsupported_mask")
            size = n + (w.height * w.width if fmt == "u8" else 0)
            data = bytearray()
            async for chunk in resp.aiter_bytes():
                if len(data) + len(chunk) > size:
                    raise FetchError("oversize")
                data.extend(chunk)
        if len(data) != size:
            raise FetchError("truncated")
        return Tile(
            np.frombuffer(data, dtype=dtype, count=n // dtype.itemsize).reshape(shape),
            np.ones(shape[1:], bool)
            if fmt == "none"
            else np.frombuffer(data, offset=n, dtype=bool).reshape(shape[1:]),
        )
