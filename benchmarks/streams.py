"""Compare warm 128x128 crops from 1024x1024 immutable local files."""

import asyncio, time, tempfile
from pathlib import Path
import numpy as np
from PIL import Image
from axicon import Config, Request
from axicon.pixels import Pixels


async def speed(root, name, mb):
    cfg = Config(
        name="bench",
        entrypoint="a:b",
        version="1",
        sources={"disk": str(root)},
        size=[128, 128],
        dtype="uint8",
        bands=[1, 2, 3],
        raster_workers=1,
        decode_cache_mb=mb,
    )
    reader = Pixels(cfg)
    requests = [
        Request(
            request_id=str(i),
            model_version="1",
            source="disk",
            revision="v1",
            image_id=name,
            window=dict(width=128, height=128, x=(i * 151) % 895, y=(i * 79) % 895),
        )
        for i in range(32)
    ]
    try:
        await reader.read(requests[0])
        times = []
        for _ in range(3):
            start = time.perf_counter()
            for r in requests:
                await reader.read(r)
            times.append(time.perf_counter() - start)
        return len(requests) / np.median(times)
    finally:
        await reader.close()


async def main(root):
    (root / "v1").mkdir()
    im = Image.fromarray(
        np.random.default_rng(0).integers(0, 256, (1024, 1024, 3), dtype=np.uint8)
    )
    for name in ["sample.jpg", "sample.png", "sample.jp2", "sample.tif"]:
        im.save(root / "v1" / name)
        base = await speed(root, name, 0)
        cached = await speed(root, name, 16)
        print(
            name, round(base, 1), round(cached, 1), round(cached / base, 2), flush=True
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(main(Path(d)))
