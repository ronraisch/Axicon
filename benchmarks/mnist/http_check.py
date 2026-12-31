"""Exercise all held-out inputs through a running local server."""

import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image


async def check():
    data = Path("data/r1")
    data.mkdir(parents=True, exist_ok=True)
    with np.load("../../holdout.npz") as f:
        gold = f["scores"].argmax(1)
        for i, x in enumerate(f["pixels"]):
            Image.fromarray(x[0]).save(data / f"{i}.png")
    sem = asyncio.Semaphore(4)
    timings = []
    async with httpx.AsyncClient(
        base_url="http://127.0.0.1:8080", trust_env=False
    ) as client:

        async def request(i):
            payload = dict(
                source="local",
                model_version="1",
                revision="r1",
                image_id=f"{i}.png",
                request_id=str(i),
                window=dict(x=0, y=0, height=28, width=28),
            )
            async with sem:
                start = time.perf_counter()
                r = await client.post("/v1/predict", json=payload)
                r.raise_for_status()
                assert r.json()["class_id"] == gold[i]
                timings.append(1000 * (time.perf_counter() - start))
            return payload

        t = time.perf_counter()
        req = await asyncio.gather(*(request(i) for i in range(len(gold))))
        total = time.perf_counter() - t
        Path("requests.json").write_text(json.dumps(req))
        print(
            json.dumps(
                dict(
                    matched=len(gold),
                    seconds=total,
                    fps=len(gold) / total,
                    percentiles_ms=np.percentile(timings, [50, 95, 99]).tolist(),
                ),
                indent=2,
            )
        )


asyncio.run(check())
