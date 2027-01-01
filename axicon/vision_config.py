"""Serializable inference policy. No client imports or credentials here."""

from typing import Literal
from urllib.parse import urlsplit
from pydantic import Field, model_validator
from . import Strict


class Server(Strict):
    image: str = Field(
        pattern=r"^[a-z0-9][a-zA-Z0-9_.:/-]+(@sha256:[0-9a-f]{64}|:v[0-9][\w.-]*)$"
    )
    pvc: str = Field(pattern=r"^[a-z0-9][a-z0-9.-]*$")
    product: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    cpu: int = Field(4, gt=0)
    memory_gi: int = Field(24, gt=0)
    parallel: int = Field(1, ge=1, le=8)
    sequences: int = Field(16, gt=0)
    utilization: float = Field(0.85, gt=0, lt=1)
    quantization: Literal["awq", "gptq", "fp8", "bitsandbytes"] | None = None

    def args(self, model, embedding):
        args = [
            "--model",
            "/models",
            "--served-model-name",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
            "--max-num-seqs",
            str(self.sequences),
            "--gpu-memory-utilization",
            str(self.utilization),
            "--tensor-parallel-size",
            str(self.parallel),
        ]
        if embedding:
            args += ["--runner", "pooling"]
        if self.quantization:
            args += ["--quantization", self.quantization]
        return args


class Endpoint(Strict):
    triton_secret: str | None = Field(None, pattern=r"^[a-z0-9][a-z0-9.-]*$")
    model: str = Field(pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_./:-]*$")
    url: str | None = None
    secret: str | None = Field(None, pattern=r"^[a-z0-9][a-z0-9.-]*$")
    server: Server | None = None

    @model_validator(mode="after")
    def valid(self):
        if self.server:
            if self.url or self.secret:
                raise ValueError("dedicated server uses loopback only")
        else:
            p = urlsplit(self.url or "")
            if (
                not p.hostname
                or p.username is not None
                or p.password
                or p.query
                or p.fragment
                or (
                    p.scheme != "https"
                    and not (
                        p.scheme == "http"
                        and p.hostname in {"localhost", "127.0.0.1", "::1"}
                    )
                )
            ):
                raise ValueError(
                    "use an HTTPS base URL without credentials or loopback"
                )
        return self


class Profile(Strict):
    long_edge: int = Field(1536, ge=32, le=8192)
    frames: int = Field(8, ge=1, le=64)
    max_tokens: int = Field(256, ge=1, le=32768)
    concurrency: int = Field(4, ge=1, le=64)
    server: Server | None = None


class Vision(Strict):
    endpoint: str = Field(pattern="^[a-zA-Z0-9_-]+$")
    target: Endpoint | None = None
    task: Literal[
        "vqa",
        "captioning",
        "visual_classification",
        "grounding",
        "visual_verification",
        "visual_comparison",
        "embedding",
        "video_qa",
        "structured_extraction",
    ] = "vqa"
    prompt: str = Field("", max_length=8192)
    classes: list[str] = []
    output: dict | None = None
    profile: Profile = Profile()
    candidates: list[Profile] = Field(default_factory=list, max_length=12)
    verify_below: float | None = Field(None, ge=0, le=1)
    context: float = Field(1.5, ge=1, le=5)
    max_crops: int = Field(16, gt=0, le=128)

    @model_validator(mode="after")
    def policy(self):
        if self.task == "visual_classification" and not self.classes:
            raise ValueError("provide classes")
        if self.task == "structured_extraction" and not self.output:
            raise ValueError("provide output schema")
        if self.verify_below is not None and (
            self.task != "visual_verification" or not self.prompt
        ):
            raise ValueError("hybrid requires verification prompt")
        if self.output and self.task != "structured_extraction":
            raise ValueError("use structured_extraction for custom schemas")
        if (
            self.target
            and not self.target.server
            and any(p.server for p in [self.profile, *self.candidates])
        ):
            raise ValueError("cannot tune a shared server")
        return self


def sidecar(pod, v):
    target = v.target
    server = v.profile.server or target.server
    selector = pod.setdefault("nodeSelector", {})
    if selector.setdefault("nvidia.com/gpu.product", server.product) != server.product:
        raise ValueError("worker and sidecar need compatible GPU nodes")
    limits = {
        "cpu": str(server.cpu),
        "memory": f"{server.memory_gi}Gi",
        "nvidia.com/gpu": str(server.parallel),
    }
    pod["volumes"].extend(
        [
            dict(
                name="model-store",
                persistentVolumeClaim=dict(claimName=server.pvc, readOnly=True),
            ),
            dict(name="shm", emptyDir={"medium": "Memory"}),
        ]
    )
    probe = {
        "exec": {
            "command": [
                "python",
                "-c",
                "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2)",
            ]
        },
        "periodSeconds": 5,
        "timeoutSeconds": 4,
    }
    pod["containers"].append(
        dict(
            name="vllm",
            image=server.image,
            args=server.args(target.model, v.task == "embedding"),
            resources=dict(requests=limits, limits=limits),
            securityContext=pod["containers"][0]["securityContext"].copy(),
            env=[
                dict(name="HOME", value="/tmp"),
                dict(name="HF_HUB_OFFLINE", value="1"),
                dict(name="VLLM_NO_USAGE_STATS", value="1"),
            ],
            volumeMounts=[
                dict(name="model-store", mountPath="/models", readOnly=True),
                dict(name="shm", mountPath="/dev/shm"),
            ],
            startupProbe={**probe, "failureThreshold": 120},
            readinessProbe=probe,
        )
    )
