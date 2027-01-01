"""OpenAI-compatible vision over inline pixels. No user-supplied URLs."""

import asyncio
import base64
import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
import numpy as np
from pydantic import BaseModel
from .vision_config import Endpoint, Profile


def encode(rgb, edge):
    from PIL import Image

    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("expected uint8 HWC RGB")
    image = Image.fromarray(rgb)
    image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        },
    }


def schema_for(fields):
    return {
        "type": "object",
        "additionalProperties": False,
        "required": list(fields),
        "properties": fields,
    }


def validator(schema):
    from jsonschema import Draft202012Validator

    def check(x):
        if isinstance(x, list):
            for item in x:
                check(item)
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("$id", "$dynamicRef", "$recursiveRef") or (
                    k == "$ref" and (not isinstance(v, str) or not v.startswith("#/"))
                ):
                    raise ValueError("only local schema references")
                check(v)

    check(schema)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


class VLM:
    """Reusable sync/async client. Input is RGB HWC or a sequence of RGB frames."""

    def __init__(
        self,
        model,
        *,
        base_url=None,
        api_key=None,
        profile=None,
        timeout=30,
        transport=None,
    ):
        import httpx
        from openai import OpenAI

        target = Endpoint(model=model, url=base_url or os.environ["AXICON_VLM_URL"])
        self.model = model
        self.profile = profile or Profile()
        self.limit = BoundedSemaphore(self.profile.concurrency)
        self.pool = ThreadPoolExecutor(self.profile.concurrency)
        self.metrics = None
        self.client = OpenAI(
            base_url=target.url,
            api_key=api_key or os.getenv("AXICON_VLM_KEY") or "local",
            max_retries=0,
            timeout=timeout,
            http_client=httpx.Client(
                transport=transport,
                trust_env=False,
                follow_redirects=False,
                timeout=timeout,
            ),
        )

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.client.close()

    async def aask(self, *args, **kwargs):
        return await asyncio.to_thread(self.ask, *args, **kwargs)

    def ask(
        self, image, question="", response_model=None, *, embedding=False, video=False
    ):
        if response_model is bool:
            return self.ask(
                image,
                question,
                schema_for({"answer": {"type": "boolean"}}),
                video=video,
            )["answer"]
        with self.limit:
            frames = (
                [image]
                if isinstance(image, np.ndarray) and image.ndim == 3
                else list(image)
            )
            if not frames:
                raise ValueError("empty image list")
            if len(frames) > 64 and not video:
                raise ValueError("too many images")
            if video and len(frames) > self.profile.frames:
                frames = [
                    frames[i]
                    for i in np.linspace(
                        0, len(frames) - 1, self.profile.frames, dtype=int
                    )
                ]
            parts = [encode(x, self.profile.long_edge) for x in frames]
            if question:
                parts.append(dict(type="text", text=question))
            messages = [dict(role="user", content=parts)]
            start = time.perf_counter()
            if embedding:
                from openai.types import CreateEmbeddingResponse

                result = self.client.post(
                    "/embeddings",
                    body=dict(
                        model=self.model, messages=messages, encoding_format="float"
                    ),
                    cast_to=CreateEmbeddingResponse,
                )
                vector = result.data[0].embedding
                if not vector or np.ndim(vector) != 1 or not np.isfinite(vector).all():
                    raise ValueError("invalid embedding")
                return vector
            options = {}
            if response_model is not None:
                schema = (
                    response_model
                    if isinstance(response_model, dict)
                    else response_model.model_json_schema()
                )
                validate = validator(schema)
                options["response_format"] = dict(
                    type="json_schema",
                    json_schema=dict(name="result", schema=schema, strict=True),
                )
            pieces = []
            with self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0,
                max_tokens=self.profile.max_tokens,
                stream=True,
                **options,
            ) as stream:
                reason = None
                for chunk in stream:
                    if not chunk.choices:
                        continue
                    row = chunk.choices[0]
                    if row.delta.refusal:
                        raise ValueError("model refusal")
                    if row.delta.content:
                        if not pieces and self.metrics:
                            self.metrics.labels("vlm_ttft").observe(
                                time.perf_counter() - start
                            )
                        pieces.append(row.delta.content)
                    if row.finish_reason:
                        reason = row.finish_reason
            text = "".join(pieces).strip()
            if reason != "stop" or not text:
                raise ValueError("incomplete answer")
            if self.metrics:
                self.metrics.labels("vlm_total").observe(time.perf_counter() - start)
            if response_model is None:
                return text
            obj = json.loads(text)
            if not validate.is_valid(obj):
                raise ValueError("invalid answer schema")
            if isinstance(response_model, dict):
                return obj
            return response_model.model_validate(obj)


class Verification(BaseModel):
    found: bool
    explanation: str


class Remote:
    def __init__(self, c):
        self.v = v = c.vision
        target = v.target or Endpoint(
            model=v.endpoint, url=os.environ["AXICON_VLM_URL"]
        )
        if target.secret and not os.getenv("AXICON_VLM_KEY"):
            raise ValueError("missing model credential")
        self.client = VLM(
            target.model,
            base_url=target.url or "http://127.0.0.1:8000/v1",
            api_key="local"
            if target.server or (v.target and not target.secret)
            else None,
            profile=v.profile,
            timeout=c.timeout,
        )
        if v.output:
            validator(v.output)
        if target.server:
            # Do not start the Rabbit consumer or decoder until the sidecar is ready.
            import httpx

            with httpx.Client(trust_env=False, timeout=2) as client:
                for _ in range(100):
                    try:
                        if client.get("http://127.0.0.1:8000/health").is_success:
                            break
                    except httpx.HTTPError:
                        pass
                    time.sleep(3)
                else:
                    raise TimeoutError("model server startup")

    def preprocess(self, tile):
        return tile.pixels.transpose(1, 2, 0)

    def postprocess(self, out, tile):
        return out

    def infer(self, data):
        if isinstance(data, tuple):
            images, question = data
        else:
            images, question = data, None
        v = self.v
        prompt = question or v.prompt
        if question and v.prompt:
            prompt = v.prompt + "\n" + question
        t = v.task
        if t == "embedding":
            return dict(embedding=self.client.ask(images, prompt, embedding=True))
        if t == "visual_classification":
            return self.client.ask(
                images,
                prompt + " Choose one label from " + json.dumps(v.classes),
                schema_for({"label": {"type": "string", "enum": v.classes}}),
            )
        if t == "visual_verification":
            return self.client.ask(images, prompt, Verification).model_dump()
        if t == "structured_extraction":
            return dict(
                result=self.client.ask(
                    images, prompt or "Extract the requested fields.", v.output
                )
            )
        if t == "grounding":
            schema = schema_for(
                {
                    "boxes": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "number", "minimum": 0, "maximum": 1},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                    }
                }
            )
            boxes = self.client.ask(
                images, prompt + " Return normalized xyxy boxes in [0,1].", schema
            )["boxes"]
            h, w = images[0].shape[:2]
            if any(x >= r or y >= b for x, y, r, b in boxes):
                raise ValueError("unordered box")
            return dict(boxes=[[x * w, y * h, r * w, b * h] for x, y, r, b in boxes])
        default = {
            "captioning": "Describe this image.",
            "visual_comparison": "Compare these two images.",
        }
        return dict(
            answer=self.client.ask(
                images,
                prompt or default.get(t, "Describe the frames."),
                video=t == "video_qa",
            )
        )

    def verify(self, result, tile):
        rgb = self.preprocess(tile)
        h, w = rgb.shape[:2]
        pairs = []
        for row in result["detections"]:
            if row["score"] >= self.v.verify_below:
                continue
            if len(pairs) >= self.v.max_crops:
                row["verification_skipped"] = True
                continue
            x, y, r, b = row["xyxy"]
            dx = (r - x) * (self.v.context - 1) / 2
            dy = (b - y) * (self.v.context - 1) / 2
            crop = rgb[
                max(0, int(y - dy)) : min(h, int(np.ceil(b + dy))),
                max(0, int(x - dx)) : min(w, int(np.ceil(r + dx))),
            ]
            if not crop.size or not (0 <= x < r <= w and 0 <= y < b <= h):
                raise ValueError("invalid detector box")
            pairs.append((row, crop))
        for (row, _), answer in zip(
            pairs, self.client.pool.map(self.infer, [p[1] for p in pairs]), strict=True
        ):
            row["verification"] = answer
        return result
