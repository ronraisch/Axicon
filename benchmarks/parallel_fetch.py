"""Loopback crop-server benchmark. Run with python benchmarks/parallel_fetch.py."""

import asyncio
import socket
import tempfile
import time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin
import uvicorn
from axicon import Config, Request, FetchPolicy
from axicon.crops import crop_app
from axicon.pixels import Pixels


async def run(root, listener):
    data = np.random.default_rng(42).integers(
        0, 65536, (3, 1024, 1024), dtype=np.uint16
    )
    (root / "v1").mkdir()
    with rasterio.open(
        root / "v1/test.tif",
        "w",
        driver="GTiff",
        width=1024,
        height=1024,
        count=3,
        dtype="uint16",
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        transform=from_origin(0, 1024, 1, 1),
    ) as ds:
        ds.write(data)
    c = Config(
        name="bench",
        version="1",
        entrypoint="unused:X",
        sources={"disk": str(root)},
        size=[1024, 1024],
        bands=[1, 2, 3],
    )
    app = crop_app(c, "disk")
    active = peak = 0

    async def measured(scope, receive, send):
        nonlocal active, peak
        if scope["type"] != "http":
            return await app(scope, receive, send)
        active += 1
        peak = max(peak, active)
        try:
            if delay:
                await asyncio.sleep(delay)
            await app(scope, receive, send)
        finally:
            active -= 1

    server = uvicorn.Server(uvicorn.Config(measured, log_level="error", ws="none"))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    while not server.started:
        if task.done():
            await task
        await asyncio.sleep(0.01)
    url = f"http://127.0.0.1:{listener.getsockname()[1]}/window"
    request = Request(
        request_id="sample",
        model_version="1",
        source="api",
        image_id="test.tif",
        revision="v1",
        window=dict(x=0, y=0, width=1024, height=1024),
    )
    try:
        print("delay_ms,parts,parents,limit,peak,median_ms,p95_ms", flush=True)
        for delay in [0, 0.02]:
            for parts, parents in [(4, 1), (16, 1), (4, 4)]:
                for limit in [1, 2, 4, 8] if parts > 4 or parents > 1 else [1, 2, 4]:
                    opts = dict(split_at_pixels=1024**2 // parts + 1)
                    if "max_concurrency" in FetchPolicy.model_fields:
                        opts["max_concurrency"] = limit
                    elif limit != 1:
                        continue
                    cfg = c.model_copy(
                        update=dict(
                            sources={"api": url}, fetch={"api": FetchPolicy(**opts)}
                        )
                    )
                    reader = Pixels(cfg)
                    try:
                        await reader.read(request)
                        times = []
                        peak = 0
                        for _ in range(10):
                            start = time.perf_counter()
                            results = await asyncio.gather(
                                *(reader.read(request) for _ in range(parents))
                            )
                            times.append(1000 * (time.perf_counter() - start))
                            for tile in results:
                                np.testing.assert_array_equal(tile.pixels, data)
                                assert tile.valid.all()
                        assert (
                            peak <= limit
                            if "max_concurrency" in opts
                            else peak <= parents
                        )
                        print(
                            f"{delay * 1000:.0f},{parts},{parents},{limit},{peak},{np.median(times):.1f},{np.percentile(times, 95):.1f}",
                            flush=True,
                        )
                    finally:
                        await reader.close()
    finally:
        server.should_exit = True
        await task


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        asyncio.run(run(Path(d), sock))
