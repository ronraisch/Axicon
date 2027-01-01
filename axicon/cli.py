import argparse
import sys
from pathlib import Path

import yaml

from . import Config
from .deploy import render


def main():
    p = argparse.ArgumentParser(prog="axicon")
    p.add_argument("--config", default="axicon.yaml")
    commands = p.add_subparsers(required=True, dest="cmd")
    g = commands.add_parser(
        "guide", help="Read a short task guide or print JSON Schema"
    )
    choice = g.add_mutually_exclusive_group()
    choice.add_argument("topic", nargs="?", default="index")
    choice.add_argument("--schema", choices=["request", "config", "answers"])
    commands.add_parser("install-skill").add_argument(
        "--claude",
        action="store_true",
        help="Install into .claude/skills for Claude Code",
    )
    v = commands.add_parser("validate")
    v.add_argument("--request", action="extend", nargs="+", default=[])
    v.add_argument("--strict-fetch", action="store_true")
    v.add_argument("--report")
    commands.add_parser("serve").add_argument("--host", default="127.0.0.1")
    d = commands.add_parser("deploy")
    d.add_argument("--image", required=True)
    d.add_argument("--secret")
    d.add_argument("--pvc")
    d.add_argument("--no-monitor", action="store_true")
    o = commands.add_parser("optimize")
    o.add_argument("tune")
    o.add_argument("holdout")
    o.add_argument("--output", default="release")
    i = commands.add_parser("init")
    i.add_argument("path")
    i.add_argument("--video", action="store_true")
    i.add_argument(
        "--backend",
        choices=["torch", "cuda", "classic", "vllm", "openai"],
        default="classic",
    )
    b = commands.add_parser("benchmark")
    b.add_argument("--request", default="request.json")
    b.add_argument("-n", type=int, default=64)
    pkg = commands.add_parser("package")
    pkg.add_argument("--output", default="image")
    pkg.add_argument("--include", action="append", default=[])
    crops = commands.add_parser("crops")
    crops.add_argument("--source", required=True)
    crops.add_argument("--max-pixels", type=int)
    crops.add_argument("--host", default="127.0.0.1")
    crops.add_argument("--port", default=8081, type=int)
    commands.add_parser("video").add_argument("--output")
    tune = commands.add_parser("optimize-video")
    tune.add_argument("--search")
    tune.add_argument("--output", default="video-release")
    from . import desk
    from .tools import register, run

    desk.register(commands)
    existing = set(commands.choices)
    register(commands)
    a = p.parse_args()
    if a.cmd == "ops":
        import json

        value = desk.run(a)
        if value is not None:
            print(json.dumps(value, indent=2, allow_nan=False))
        return
    if a.cmd == "guide":
        from .guide import show

        return show(g, a.topic, a.schema)
    if a.cmd not in existing:
        import json

        sys.path.insert(0, str(Path.cwd()))
        result = run(a)
        if result is not None:
            print(json.dumps(result, indent=2))
        return
    if a.cmd == "init":
        from .starter import init

        return init(a.path, a.backend, a.video)
    if a.cmd == "install-skill":
        root = Path(".claude" if a.claude else ".agents")
        target = root / "skills/research-to-axicon/SKILL.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x") as f:
            f.write(Path(__file__).with_name("SKILL.md").read_text())
        if a.claude:
            agents = root / "agents"
            agents.mkdir(exist_ok=True)
            for source in Path(__file__).parent.glob("axicon-*.md"):
                dest = agents / source.name
                if not dest.exists():
                    with dest.open("x") as out:
                        out.write(source.read_text())
        return
    sys.path.insert(0, str(Path.cwd()))
    c = Config.model_validate(yaml.safe_load(Path(a.config).read_text()))
    if c.video and a.cmd == "serve":
        import os

        from .fleet import shard

        if os.getenv("AXICON_SHARD"):
            shard(c, *map(int, os.environ["AXICON_SHARD"].split("/")))
    if c.batch > c.capacity or (c.engine == "triton" and c.batch != 1):
        p.error("batch exceeds capacity or Triton needs batch=1")
    if c.engine == "onnx" and c.device != "cpu":
        p.error("use Triton for GPU ONNX")
    if a.cmd in ("video", "optimize-video") or (
        c.video and a.cmd in ("serve", "validate")
    ):
        from .video import command

        return command(c, a)
    if c.video and a.cmd in ("benchmark", "optimize"):
        p.error("Use video or optimize-video with a video config")
    if a.cmd == "crops":
        import uvicorn

        from .crops import crop_app

        return uvicorn.run(
            crop_app(c, a.source, a.max_pixels), host=a.host, port=a.port
        )
    if a.cmd == "package":
        from .package import package

        return package(c, a.output, a.include)
    if a.cmd == "benchmark":
        import asyncio

        from .starter import benchmark

        if a.n < 1:
            p.error("n must be positive")
        return asyncio.run(benchmark(c, a.request, a.n))
    if a.cmd == "serve":
        import uvicorn

        from .service import create_app

        uvicorn.run(create_app(c), host=a.host, port=8080)
    elif a.cmd == "validate":
        from .engine import Engine

        Engine(c).warm()
        print("Warmup OK")
        if a.request or a.strict_fetch:
            import asyncio

            from .preflight import check

            if not asyncio.run(check(c, a.request, a.strict_fetch, a.report)):
                raise SystemExit(1)
    elif a.cmd == "deploy":
        print(render(c, a.image, a.secret, a.pvc, not a.no_monitor))
    else:
        from .optimize import optimize

        print(optimize(c, a.tune, a.holdout, a.output))
