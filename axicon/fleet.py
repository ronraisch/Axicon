"""Helm release generation and Triton server-side batching."""

import json
import re
from pathlib import Path

import yaml

from .deploy import resources


def shard(c, index, count):
    if not c.video or not 0 <= index < count <= len(c.video.streams):
        raise ValueError("invalid shard")
    if count > 1 and c.video.sync_ms is not None:
        raise ValueError("synchronized cameras must stay together")
    if (
        count > 1
        and c.video.sink
        and not c.video.sink.startswith(("http://", "https://", "rabbit:"))
    ):
        raise ValueError("use an external sink for sharding")
    streams = c.video.streams
    c.video.streams = {k: streams[k] for k in sorted(streams)[index::count]}
    return c


def chart(c, a):
    d = Path(a.output)
    if a.shards < 1 or (a.shards > 1 and not c.video):
        raise ValueError("shards require video")
    if c.video:
        shard(c.model_copy(deep=True), 0, a.shards)
    d.mkdir(parents=True)
    (d / "templates").mkdir()
    (d / "Chart.yaml").write_text(
        yaml.safe_dump(
            {
                "apiVersion": "v2",
                "name": c.name,
                "version": "0.7.0",
                "type": "application",
            }
        )
    )
    objects = []
    for i in range(a.shards):
        cfg = c.model_copy(deep=True)
        if a.shards > 1:
            cfg.name = f"{c.name}-s{i}"
            shard(cfg, i, a.shards)
        for obj in resources(cfg, a.image, a.secret, a.pvc):
            if obj["kind"] == "Deployment":
                container = obj["spec"]["template"]["spec"]["containers"][0]
                if a.shards > 1:
                    container["env"] = [
                        {"name": "AXICON_SHARD", "value": f"{i}/{a.shards}"}
                    ]
            objects.append(obj)
    (d / "values.yaml").write_text(
        yaml.safe_dump({"image": a.image, "replicas": 1, "objects": objects})
    )
    (d / "templates" / "service.yaml").write_text(
        (
            """{{- if ne (int .Values.replicas) 1 }}{{ fail "use disjoint camera shards" }}{{ end }}
"""
            if c.video
            else ""
        )
        + """{{- range .Values.objects }}
{{- if eq .kind "Deployment" }}
{{- $_ := set (first .spec.template.spec.containers) "image" $.Values.image }}
{{- $_ := set .spec "replicas" (int $.Values.replicas) }}
{{- end }}
---
{{ toYaml . }}
{{- end }}
"""
    )


def triton(c, schema, batch):
    if c.video or batch < 1 or not schema or "pixels" not in schema or len(schema) < 2:
        raise ValueError("provide stateless pixels and outputs")
    parts = [
        f'name: "{c.name}"',
        'platform: "onnxruntime_onnx"',
        f"max_batch_size: {batch}",
        f"dynamic_batching {{ max_queue_delay_microseconds: {1000 * c.wait_ms} }}",
    ]
    for name, s in schema.items():
        dtype = s["dtype"]
        dims = s["dims"]
        if (
            not re.fullmatch(r"[a-zA-Z_0-9.]+", name)
            or dtype not in {"FP32", "FP16", "INT64", "INT32", "UINT8"}
            or not isinstance(dims, list)
            or any(type(n) != int or n == 0 or n < -1 for n in dims)
        ):
            raise ValueError("invalid tensor")
        parts.append(
            ("input" if name == "pixels" else "output")
            + f' [{{name: "{name}" data_type: TYPE_{dtype} dims: {json.dumps(dims)}}}]'
        )
    return "\n".join(parts)
