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
        cache.frame = None
        drivers = {
            ".tif": "GTiff",
            ".tiff": "GTiff",
            ".jpg": "JPEG",
            ".jpeg": "JPEG",
            ".png": "PNG",
            ".webp": "WEBP",
            ".jp2": "JP2OpenJPEG",
            ".j2k": "JP2OpenJPEG",
        }
        driver = drivers.get(Path(key).suffix.lower(), "GTiff")
        cache.ds = rasterio.open(path, driver=driver, sharing=False)
        handles.add(cache.ds)
        cache.path = path
    ds = cache.ds
    width = min(ds.width - w.x, w.width)
    height = min(ds.height - w.y, w.height)
    if min(width, height) <= 0:
        raise ValueError("outside raster")
    if any(ds.dtypes[i - 1] != c.dtype for i in c.bands):
        raise ValueError("source dtype mismatch")
    # Sequential codecs can decode most of the image to serve each small crop.
    # Cache only bounded, immutable frames. GTiff stays windowed for COG ranges.
    budget = c.decode_cache_mb * 1024**2
    estimate = ds.width * ds.height * len(c.bands) * (1 + np.dtype(c.dtype).itemsize)
    if ds.driver in {"JPEG", "PNG", "WEBP", "JP2OpenJPEG"} and estimate <= budget:
        if cache.frame is None:
            cache.frame = ds.read(c.bands, masked=True)
        x = cache.frame[:, w.y : w.y + height, w.x : w.x + width].copy()
    else:
        x = ds.read(c.bands, window=Window(w.x, w.y, width, height), masked=True)
    valid = (
        np.ones((height, width), bool)
        if x.mask is np.ma.nomask
        else ~np.ma.getmaskarray(x).any(axis=0)
    )
    if (height, width) == (w.height, w.width):
        return Tile(x.filled(0), valid)
    pixels = np.zeros((len(c.bands), w.height, w.width), dtype=x.dtype)
    mask = np.zeros((w.height, w.width), bool)
    pixels[:, :height, :width] = x.filled(0)
    mask[:height, :width] = valid
    return Tile(pixels, mask)


class Pixels:
    def __init__(self, c):
        self.c = c
        self.cache = local()
        self.handles = set()
        self.pool = ThreadPoolExecutor(
            max_workers=min(c.capacity, c.raster_workers), thread_name_prefix="raster"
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
                fmt = resp.headers.get("X-Mask", "none")
                if fmt not in ("none", "u8"):
                    raise ValueError("unsupported mask")
                size = n + (int(np.prod(c.size)) if fmt == "u8" else 0)
                async for chunk in resp.aiter_bytes():
                    if len(data) + len(chunk) > size:
                        raise ValueError("oversize")
                    data.extend(chunk)
            if len(data) != size:
                raise ValueError("truncated response")
            t = Tile(
                np.frombuffer(
                    memoryview(data)[:n], dtype=np.dtype(c.dtype).newbyteorder("<")
                ).reshape(shape),
                np.ones(c.size, bool)
                if fmt == "none"
                else np.frombuffer(data, offset=n, dtype=np.bool_).reshape(c.size),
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
