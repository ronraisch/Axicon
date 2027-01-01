"""Scaffold a working service and benchmark the actual request pipeline."""

import asyncio, json, time
from pathlib import Path
import numpy as np
import yaml
from . import Request

CLASSIC = """from axicon import VisionModel

class Model(VisionModel):
    def predict_batch(self, x):
        return {"mean": x.mean(axis=(1, 2, 3))}
"""
TORCH = """import torch
from axicon import VisionModel

class Network(torch.nn.Module):
    def forward(self, x):
        return {"mean": x.mean(dim=(1, 2, 3))}

class Model(VisionModel):
    def load_model(self, weights):
        net = Network()
        if weights:
            net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        return net
"""


def init(path, backend, video=False):
    import rasterio
    from rasterio.transform import from_origin

    root = Path(path)
    root.mkdir()
    remote = backend in ("vllm", "openai")
    torch = backend not in ("classic", "vllm", "openai")
    cfg = dict(
        name="my-vision",
        version="1",
        entrypoint="algorithm:Model",
        engine="torch" if torch else "python",
        device="cuda" if backend == "cuda" else "cpu",
        size=[128, 128],
        batch=4,
        sources={"nfs": "data"},
    )
    if video:
        cfg.update(
            size=[180, 320],
            bands=[1, 2, 3],
            dtype="uint8",
            sources={},
            video={"streams": {"camera1": {"uri": "env://CAMERA_1"}}},
        )
        (root / "search.yaml").write_text(
            "frames: 120\nbatches: [1, 4]\nbuffers: [2, 8]\ncopies: [1, 2]\n"
        )
    if remote:
        cfg.pop("entrypoint")
        cfg.update(
            engine=backend,
            bands=[1, 2, 3],
            dtype="uint8",
            batch=1,
            vision=dict(
                endpoint="vision-large",
                task="video_qa" if video else "vqa",
                prompt="Describe what you see.",
            ),
        )
        if video:
            cfg["video"]["window"] = 4
    (root / "axicon.yaml").write_text(yaml.safe_dump(cfg))
    if not remote:
        (root / "algorithm.py").write_text(TORCH if torch else CLASSIC)
    if not video:
        (root / "data/v1").mkdir(parents=True)
        rng = np.random.default_rng(42)
        for name in [] if remote else ["tune", "holdout"]:
            x = rng.integers(0, 65536, (16, 1, 128, 128), dtype=np.uint16)
            np.savez(root / (name + ".npz"), pixels=x)
        with rasterio.open(
            root / "data/v1/test.tif",
            "w",
            driver="GTiff",
            width=128,
            height=128,
            count=3 if remote else 1,
            dtype="uint8" if remote else "uint16",
            transform=from_origin(0, 128, 1, 1),
        ) as ds:
            ds.write(
                rng.integers(0, 256, (3, 128, 128), dtype=np.uint8) if remote else x[0]
            )
        r = Request(
            request_id="test",
            model_version="1",
            source="nfs",
            revision="v1",
            image_id="test.tif",
            window=dict(x=0, y=0, width=128, height=128),
        )
        (root / "request.json").write_text(r.model_dump_json(by_alias=True))
    (root / "requirements.txt").write_text(
        "axicon-serving"
        + (
            ("[torch,video]" if torch else "[video]")
            if video
            else ("[torch]" if torch else "")
        )
        + "==0.8.0\n"
    )
    (root / "Containerfile").write_text("""ARG BASE=python:3.12-slim
FROM ${BASE}
WORKDIR /app
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY algorithm.py axicon.yaml ./
USER 10001
CMD ["axicon","serve","--host","0.0.0.0"]
""")
    if remote:
        (root / "requirements.txt").write_text(
            "axicon-serving[" + ("video," if video else "") + "vlm]==0.8.0\n"
        )
        d = root / "Containerfile"
        d.write_text(
            d.read_text().replace("COPY algorithm.py axicon.yaml", "COPY axicon.yaml")
        )
    (root / ".dockerignore").write_text(
        "*\n!algorithm.py\n!axicon.yaml\n!requirements.txt\n"
    )
    (root / ".gitignore").write_text(
        "*.npz\ndata/\nrelease/\n*.pt\n*.onnx\n__pycache__/\n"
    )
    check = "axicon video --output results.jsonl" if video else "axicon benchmark -n 8"
    topic = "video" if video else "model"
    (root / "AGENTS.md").write_text(
        f"""# Working on this Axicon service

Start here in the service directory. Run `axicon guide {topic}` and read axicon.yaml and algorithm.py. For exact fields use `axicon guide --schema config`. The SDK source is unnecessary for ordinary model changes.

1. Establish the original transform, output coordinates, weights and independent examples. Preserve research code and secrets outside the service.
2. Keep input shapes and the batch axis stable. Update tests for edge cases and compare predictions to the baseline on held-out data.
3. After reviewing code and configuring local inputs, run `axicon validate` then `{check}`. Use a fresh output path for each replay. Synthetic samples prove wiring only.
4. Use `axicon guide verify` for accuracy and speed. Report commit, hardware, input size, p95 and missing evidence. Use `axicon guide debug` for failures and `axicon guide release` for deployment planning. Publish or deploy only on explicit instruction.
""",
        encoding="utf-8",
    )
    if remote:
        doc = root / "AGENTS.md"
        doc.write_text(
            doc.read_text()
            .replace(" and algorithm.py", "")
            .replace(
                "Start here",
                "Set AXICON_VLM_URL to the approved /v1 base and inject AXICON_VLM_KEY outside Git. Replace vision-large with the served model ID or use its catalog binding. Start here",
            )
        )
    (root / "CLAUDE.md").write_text("@AGENTS.md\n")
    dest = root / ".agents/skills/research-to-axicon"
    dest.mkdir(parents=True)
    (dest / "SKILL.md").write_bytes(Path(__file__).with_name("SKILL.md").read_bytes())
    print(
        f"cd {root} && export CAMERA_1=/path/to/video.mp4 && axicon validate && axicon video"
        if video
        else f"cd {root} && axicon validate && axicon benchmark"
    )


async def benchmark(c, path, n):
    from .service import Runtime

    r = Request.model_validate_json(Path(path).read_text())
    rt = Runtime(c.model_copy(update={"amqp": None}))
    lat = []

    async def request(i):
        start = time.perf_counter()
        result = await rt.predict(r.model_copy(update={"request_id": str(i)}), "http")
        lat.append((time.perf_counter() - start) * 1000)
        return result

    async with rt.lifespan(None):
        first = await request(-1)
        lat.clear()
        start = time.perf_counter()
        for i in range(0, n, c.capacity):
            await asyncio.gather(
                *(request(j) for j in range(i, min(i + c.capacity, n)))
            )
        elapsed = time.perf_counter() - start
    print(
        json.dumps(
            dict(
                count=n,
                tiles_s=n / elapsed,
                p50_ms=np.median(lat),
                p95_ms=np.percentile(lat, 95),
                sample=first,
            ),
            indent=2,
        )
    )
