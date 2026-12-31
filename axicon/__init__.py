from dataclasses import dataclass
from importlib import import_module
from typing import Literal

import numpy as np
from pydantic import (
    model_validator,
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Window(Strict):
    x: NonNegativeInt
    y: NonNegativeInt
    width: PositiveInt
    height: PositiveInt


class Request(Strict):
    schema_version: Literal[1] = Field(1, alias="schema")
    request_id: str = Field(min_length=1, max_length=120)
    job_id: str = ""
    model_version: str
    source: str
    image_id: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,199}$")
    revision: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    window: Window


class FetchPolicy(Strict):
    max_concurrency: int = Field(4, ge=1, le=100)
    split_at_pixels: int | None = Field(None, ge=2)
    max_depth: int = Field(8, ge=0, le=24)
    max_requests: PositiveInt = 256
    retries: int = Field(1, ge=0, le=4)
    attempt_seconds: float = Field(5, gt=0)
    ambiguous_depth: int = Field(3, ge=0, le=8)
    size_statuses: list[Literal[400, 413, 422, 500, 502, 503, 504]] = Field(
        default=[413]
    )


class Config(Strict):
    fetch: dict[str, FetchPolicy] = {}
    name: str = Field(pattern="^[a-z][a-z0-9-]{0,39}$")
    version: str
    entrypoint: str
    weights: str = ""
    engine: Literal["python", "onnx", "torch", "compile", "triton"] = "python"
    device: Literal["cpu", "cuda"] = "cpu"
    sources: dict[str, str]
    bands: list[PositiveInt] = Field(default=[1], min_length=1)
    dtype: Literal["uint8", "uint16", "float32"] = "uint16"
    size: tuple[PositiveInt, PositiveInt]
    batch: PositiveInt = 1
    wait_ms: NonNegativeInt = 3
    capacity: PositiveInt = 8
    raster_workers: PositiveInt = 4
    decode_cache_mb: NonNegativeInt = 16
    cpu_threads: NonNegativeInt = 0
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"
    gpu: Literal["auto", "V100", "L4", "H100", "A100"] = "auto"
    amqp: tuple[str, str] | None = None
    timeout: PositiveInt = 30
    resources: dict[str, str] = {"cpu": "1", "memory": "1Gi"}
    p95_ms: PositiveInt = 200
    max_drop: float = Field(0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_fetch_sources(self):
        for name in self.fetch:
            if not self.sources.get(name, "").startswith(("http://", "https://")):
                raise ValueError(f"fetch policy requires HTTP source {name}")
        return self


@dataclass
class Tile:
    pixels: np.ndarray
    valid: np.ndarray


PixelBlock = Tile


class VisionModel:
    def preprocess(self, tile):
        return tile.pixels.astype(np.float32)

    def postprocess(self, outputs, tile):
        return {k: v.tolist() for k, v in outputs.items()}


def load(path):
    mod, attr = path.split(":")
    return getattr(import_module(mod), attr)
