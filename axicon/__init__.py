from dataclasses import dataclass
from importlib import import_module
from typing import Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    model_validator,
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Window(Strict):
    x: NonNegativeInt
    y: NonNegativeInt
    width: PositiveInt
    height: PositiveInt


class ImageRef(Strict):
    source: str
    image_id: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,199}$")
    revision: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,64}$")
    window: Window


class Prompt(Strict):
    points: list[tuple[float, float]] = Field(default_factory=list, max_length=512)
    labels: list[Literal[0, 1]] = Field(default_factory=list, max_length=512)
    box: tuple[float, float, float, float] | None = None

    @model_validator(mode="after")
    def check(self):
        if len(self.points) != len(self.labels) or not (self.points or self.box):
            raise ValueError("provide points with binary labels or a box")
        if self.box and not (self.box[0] < self.box[2] and self.box[1] < self.box[3]):
            raise ValueError("unordered box")
        return self


class Request(ImageRef):
    schema_version: Literal[1] = Field(1, alias="schema")
    request_id: str = Field(min_length=1, max_length=120)
    job_id: str = ""
    model_version: str
    prompt: Prompt | None = None
    question: str | None = Field(None, min_length=1, max_length=4096)
    pair: ImageRef | None = None


class Native(Strict):
    task: Literal["detection", "segmentation", "dense", "tracking"]
    protocol: Literal["predict", "prompt", "vision"]
    module: str
    factory: str
    predictor: str | None = None
    variant: str | None = None
    threshold: float = Field(0.5, ge=0, le=1)
    wheel: str | None = None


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


class Camera(Strict):
    uri: str
    roi: tuple[NonNegativeInt, NonNegativeInt, PositiveInt, PositiveInt] | None = None
    offset: float = 0
    priority: int = Field(1, ge=1, le=16)
    start: float = Field(0, ge=0)


class Video(Strict):
    streams: dict[str, Camera]
    mode: Literal["offline", "paced", "live"] = "offline"
    decoder: Literal["auto", "cpu", "nvdec", "torchcodec"] = "auto"
    decode_threads: PositiveInt = 1
    policy: Literal[
        "process_all",
        "latest",
        "fixed_fps",
        "adaptive",
        "adaptive_motion",
        "deadline",
        "motion_based",
    ] = "process_all"
    fps: float = Field(10, gt=0)
    min_fps: float = Field(1, gt=0)
    buffer: PositiveInt = 8
    latency_ms: PositiveInt = 500
    stale_seconds: float = Field(10, gt=0)
    reset_seconds: float = Field(10, gt=0)
    reconnects: NonNegativeInt = 5
    motion_threshold: float = Field(3, ge=0)
    deduplicate: bool = False
    window: PositiveInt = 1
    stride: PositiveInt = 1
    sync_ms: NonNegativeInt | None = None
    tracker: Literal["byte", "bot"] | None = None
    track_lost_seconds: float = Field(1.0, gt=0, allow_inf_nan=False)
    heads: dict[str, str] = {}
    fast_model: str | None = None
    checkpoint_dir: str | None = None
    checkpoint_every: PositiveInt = 30
    clips_dir: str | None = None
    pre_seconds: float = Field(2, ge=0)
    post_seconds: float = Field(2, ge=0)
    clip_frames: PositiveInt = 180
    event_gap: float = Field(0.5, ge=0)
    sink: str | None = None
    max_frames: PositiveInt | None = None

    @model_validator(mode="after")
    def check(self):
        import re

        if not self.streams or any(
            not re.fullmatch("[A-Za-z0-9_-]{1,64}", s) for s in self.streams
        ):
            raise ValueError("invalid camera IDs")
        if self.min_fps > self.fps:
            raise ValueError("min_fps exceeds fps")
        if self.sync_ms is not None and self.policy == "latest":
            raise ValueError("latest breaks sync")
        return self


from .vision_config import Vision


class Config(Strict):
    vision: Vision | None = None
    native: Native | None = None
    video: Video | None = None
    fetch: dict[str, FetchPolicy] = {}
    name: str = Field(pattern="^[a-z][a-z0-9-]{0,39}$")
    version: str
    entrypoint: str = ""
    weights: str = ""
    engine: Literal[
        "python", "onnx", "torch", "compile", "triton", "vllm", "openai"
    ] = "python"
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
    quality_metric: str | None = None
    max_drop: float = Field(0, ge=0, le=1)

    @model_validator(mode="after")
    def validate_fetch_sources(self):
        remote = self.engine in ("vllm", "openai")
        if remote and (
            not self.vision or self.native or self.device != "cpu" or self.weights
        ):
            raise ValueError("remote inference requires vision and a CPU client")
        if not remote and not self.entrypoint:
            raise ValueError("local adapter entrypoint required")
        if self.vision:
            v = self.vision
            if self.dtype != "uint8" or self.bands != [1, 2, 3]:
                raise ValueError("vision requires RGB uint8")
            if remote != (v.verify_below is None):
                raise ValueError("use verify_below only after a detector")
            if self.video and (
                self.video.fast_model
                or self.video.decoder == "torchcodec"
                or v.task == "visual_comparison"
                or (remote and self.video.tracker)
            ):
                raise ValueError("use single-model PyAV video")
            if v.task == "video_qa" and not self.video:
                raise ValueError("video_qa requires video")
            if (
                self.video
                and not v.prompt
                and v.task in ("video_qa", "vqa", "visual_verification", "grounding")
            ):
                raise ValueError("provide video prompt")

        if self.native:
            if (
                self.engine != "python"
                or self.dtype != "uint8"
                or self.bands != [1, 2, 3]
            ):
                raise ValueError(
                    "native inference requires RGB uint8 and engine python"
                )
            if bool(self.video) != (self.native.task == "tracking"):
                raise ValueError("tracking requires a video source")
            if self.video and (
                not self.video.tracker
                or self.video.window != 1
                or self.video.fast_model
            ):
                raise ValueError("tracking needs one frame per sample and a tracker")
            if self.native.protocol == "prompt" and self.native.task != "segmentation":
                raise ValueError("prompts require segmentation")
        if self.video:
            if self.video.sync_ms is not None and self.batch < len(self.video.streams):
                raise ValueError("sync requires batch >= stream count")
            if (
                self.video.decoder == "torchcodec"
                and self.device == "cuda"
                and self.engine not in ("torch", "compile")
            ):
                raise ValueError("device frames require a torch engine")
            if self.video.decoder == "torchcodec" and self.video.mode == "live":
                raise ValueError("live inputs require PyAV")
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
        if isinstance(tile.pixels, np.ndarray):
            return tile.pixels.astype(np.float32)
        return tile.pixels.float()

    def postprocess(self, outputs, tile):
        return {k: v.tolist() for k, v in outputs.items()}


def load(path):
    mod, attr = path.split(":")
    return getattr(import_module(mod), attr)


class StatefulVideoModel(VisionModel):
    """One independent state per camera. Override consume for temporal logic."""

    def create_state(self):
        return {}

    def consume(self, outputs, frame, state):
        return self.postprocess(outputs, frame)


from .vlm import VLM as VLM
