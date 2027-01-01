"""Build an isolated image context from an explicit allowlist."""

import shutil, hashlib, json
from pathlib import Path
import yaml


def package(c, destination, extra, minimal=False):
    d = Path(destination)
    if d.exists():
        raise FileExistsError(d)
    files = [
        Path(c.entrypoint.split(":")[0].replace(".", "/") + ".py"),
        *map(Path, extra),
    ]
    if c.engine in ("vllm", "openai"):
        files = list(map(Path, extra))
    if c.native:
        files = list(map(Path, extra))
        if c.native.wheel:
            files.append(Path(c.native.wheel))
    if c.weights:
        files.append(Path(c.weights))
    for file in files:
        if (
            file.is_absolute()
            or not file.resolve().is_relative_to(Path.cwd())
            or not file.is_file()
            or ".." in file.parts
            or file.name.startswith(".")
            or file.suffix in [".env", ".key", ".pem"]
        ):
            raise ValueError(f"not an allowed project file: {file}")
    d.mkdir()
    for file in files:
        (d / file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file, d / file)
    (d / "axicon.yaml").write_text(yaml.safe_dump(c.model_dump(mode="json")))
    requirements = Path("requirements.txt")
    deps = requirements.read_text() if requirements.exists() and not minimal else ""
    extras = {"torch": "torch", "compile": "torch", "onnx": "cpu", "triton": "triton"}
    extra_spec = "[" + extras[c.engine] + "]" if c.engine in extras else ""
    if c.video:
        groups = ["tracking" if c.video.tracker else "video"]
        if c.engine in extras:
            groups.append(extras[c.engine])
        if any(cam.uri.startswith("s3://") for cam in c.video.streams.values()):
            groups.append("s3")
        extra_spec = "[" + ",".join(groups) + "]"
    if c.vision:
        extra_spec = (
            "[" + (",".join(filter(None, [extra_spec.strip("[]"), "vlm"]))) + "]"
        )
    (d / "requirements.txt").write_text(deps + f"\naxicon-serving{extra_spec}==0.8.0\n")
    (d / "Containerfile").write_text("""ARG BASE=python:3.12-slim
FROM ${BASE}
WORKDIR /app
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt .
__WHEELS__
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
USER 10001
CMD ["axicon","serve","--host","0.0.0.0"]
""")
    docker = d / "Containerfile"
    docker.write_text(
        docker.read_text().replace(
            "__WHEELS__", "COPY wheels/ wheels/" if c.native and c.native.wheel else ""
        )
    )
    manifest = {}
    for path in sorted(d.rglob("*")):
        if path.is_file():
            with path.open("rb") as f:
                manifest[str(path.relative_to(d))] = hashlib.file_digest(
                    f, "sha256"
                ).hexdigest()
    (d / "manifest.json").write_text(json.dumps(manifest, indent=2))
