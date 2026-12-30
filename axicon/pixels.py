import asyncio
import os
from concurrent.futures import ThreadPoolExecutor
from threading import local
from importlib.metadata import entry_points
from pathlib import Path

import httpx
import numpy as np

from . import Tile


def raster(root, r, c, cache, handles):
    import rasterio
    from rasterio.windows import Window

    key = f"{r.revision}/{r.image_id}"
    if root.startswith("s3://"):
        path = root.rstrip("/") + "/" + key
    else:
        base = Path(root).resolve()
        path = (base / key).resolve()
        if not path.is_relative_to(base):
            raise ValueError("outside root")
    w = r.window
    # One live dataset per worker. Revision keys must be immutable.
    if getattr(cache, "path", None) != path:
        old = getattr(cache, "ds", None)
        if old is not None:
            old.close()
            handles.discard(old)
        cache.path = None
        cache.ds = rasterio.open(path, driver="GTiff", sharing=False)
        handles.add(cache.ds)
        cache.path = path
    ds = cache.ds
    if w.x + w.width <= ds.width and w.y + w.height <= ds.height:
        x = ds.read(c.bands, window=Window(w.x, w.y, w.width, w.height), masked=True)
    else:
        if w.x >= ds.width or w.y >= ds.height:
            raise ValueError("outside raster")
        x = ds.read(
            c.bands,
            window=Window(w.x, w.y, w.width, w.height),
            masked=True,
            boundless=True,
        )
    return Tile(x.filled(0), ~np.ma.getmaskarray(x).any(axis=0))


class Pixels:
    def __init__(self, c):
        self.c = c
        self.cache = local()
        self.handles = set()
        self.pool = ThreadPoolExecutor(
            max_workers=min(c.capacity, 4), thread_name_prefix="raster"
        )
        self.client = httpx.AsyncClient(follow_redirects=False)
        self.plugins = {}
        for name, root in c.sources.items():
            if root.startswith("plugin:"):
                (ep,) = entry_points(group="axicon.pixels.v1", name=root[7:])
                self.plugins[name] = ep.load()(c, self.client)

    async def close(self):
        for p in self.plugins.values():
            if hasattr(p, "aclose"):
                await p.aclose()
        await self.client.aclose()
        await asyncio.to_thread(self.pool.shutdown, cancel_futures=True)
        for ds in self.handles:
            ds.close()

    async def read(self, r):
        c = self.c
        root = c.sources[r.source]
        shape = (len(c.bands), *c.size)
        if r.source in self.plugins:
            t = await self.plugins[r.source].read(r)
        elif root.startswith(("http://", "https://")):
            headers = {}
            if token := os.getenv("AXICON_TOKEN_" + r.source.upper()):
                headers["Authorization"] = "Bearer " + token
            n = int(np.prod(shape)) * np.dtype(c.dtype).itemsize
            data = bytearray()
            async with self.client.stream(
                "POST",
                root,
                json=dict(
                    image_id=r.image_id,
                    revision=r.revision,
                    window=r.window.model_dump(),
                    bands=c.bands,
                ),
                headers=headers,
                timeout=c.timeout,
            ) as resp:
                resp.raise_for_status()
                if resp.headers.get("X-Revision") != r.revision:
                    raise ValueError("revision mismatch")
                async for chunk in resp.aiter_bytes():
                    if len(data) + len(chunk) > n:
                        raise ValueError("oversize")
                    data.extend(chunk)
            t = Tile(
                np.frombuffer(data, dtype=np.dtype(c.dtype).newbyteorder("<")).reshape(
                    shape
                ),
                np.ones(c.size, bool),
            )
        else:
            t = await asyncio.get_running_loop().run_in_executor(
                self.pool, raster, root, r, c, self.cache, self.handles
            )
        if (
            t.pixels.shape != shape
            or t.pixels.dtype != c.dtype
            or t.valid.shape != c.size
            or t.valid.dtype != bool
        ):
            raise ValueError("invalid tile")
        return t
