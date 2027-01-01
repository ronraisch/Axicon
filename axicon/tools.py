import json
from pathlib import Path


def register(commands):
    commands.add_parser("matrix")
    x = commands.add_parser("commission")
    x.add_argument("--catalog", required=True)
    x.add_argument("--answers", required=True)
    x.add_argument("--destination", required=True)
    x.add_argument("--remote")
    x.add_argument("--include", action="append", default=[])
    x = commands.add_parser("aitune")
    x.add_argument("suite")
    x.add_argument("--output", default="compiled")
    x = commands.add_parser("certify")
    x.add_argument("suite")
    x.add_argument("--stage", choices=["integration", "production"], required=True)
    x.add_argument("--output", default="reports")
    x.add_argument("--min-rate", type=float, default=0)
    x.add_argument("--p95", type=float)
    s = commands.add_parser("studio")
    s.add_argument("--root", default=".")
    s.add_argument("--port", type=int, default=7860)
    s.add_argument("--monitor")
    commands.add_parser("inspect").add_argument("path", nargs="?", default=".")
    x = commands.add_parser("convert")
    x.add_argument(
        "--task",
        choices=["classification", "detection", "segmentation", "dense", "tracking"],
        default="classification",
    )
    x.add_argument("--variant")
    x.add_argument("--cell", type=int)
    x.add_argument("--threshold", type=float, default=0.5)
    x.add_argument("--tracker", choices=["byte", "bot"], default="byte")
    x.add_argument("--name", default="vision")
    x.add_argument("source")
    x.add_argument("weights")
    x.add_argument("destination")
    x.add_argument("--size", nargs=2, type=int, required=True)
    for k in ["mean", "std"]:
        x.add_argument("--" + k, nargs="+", type=float)
    x.add_argument("--device", default="cpu")
    x.add_argument("--drop", type=float, default=0)
    x.add_argument("--p95", type=int, default=200)
    x.add_argument("--batch", type=int)
    x = commands.add_parser("release")
    x.add_argument("tune")
    x.add_argument("holdout")
    x.add_argument("--output", default="release")
    x.add_argument("--image", default="example.invalid/axicon:review")
    x = commands.add_parser("gallery")
    x.add_argument("bundle")
    x.add_argument("directory")
    x = commands.add_parser("compare")
    x.add_argument("files", nargs="+")
    x = commands.add_parser("score")
    x.add_argument(
        "metric",
        choices=[
            "classification",
            "detection",
            "segmentation",
            "events",
            "oriented",
            "tracking",
            "retrieval",
        ],
    )
    x.add_argument("data")
    x = commands.add_parser("capacity")
    x.add_argument("trials", nargs="+")
    x.add_argument("--fps", required=True, type=float)
    x.add_argument("--latency", type=float, default=200)
    x = commands.add_parser("stress", aliases=["replay"])
    x.add_argument("url")
    x.add_argument("requests")
    x.add_argument("--concurrency", type=int, default=4)
    x.add_argument("--repeats", type=int, default=1)
    x.add_argument("--pid", type=int)
    x = commands.add_parser("gateway")
    x.add_argument("stable")
    x.add_argument("candidate")
    x.add_argument("--candidate-version")
    x.add_argument("--percent", type=float, default=0)
    x.add_argument("--shadow", type=float, default=10)
    x.add_argument("--max-disagreement", type=float, default=1)
    x.add_argument("--port", type=int, default=8090)
    x = commands.add_parser("chart")
    x.add_argument("--image", required=True)
    x.add_argument("--output", default="chart")
    x.add_argument("--shards", type=int, default=1)
    x.add_argument("--secret")
    x.add_argument("--pvc")
    x = commands.add_parser("triton-config")
    x.add_argument("schema")
    x.add_argument("--batch", type=int, default=8)


def run(a):
    import yaml

    from . import Config, quality
    from .lab import compare, release
    from .observe import capacity, profile
    from .research import convert, inventory

    def read(f):
        return json.loads(Path(f).read_text())

    def config():
        return Config.model_validate(yaml.safe_load(Path(a.config).read_text()))

    match a.cmd:
        case "aitune":
            from .aituning import tune

            return tune(config(), a.suite, a.output)
        case "certify":
            from .certify import certify

            return certify(config(), a.suite, a.stage, a.output, a.min_rate, a.p95)
        case "commission":
            from .organization import commission, read

            return commission(
                config(),
                read(a.catalog),
                read(a.answers),
                a.destination,
                a.remote,
                a.include,
            )
        case "matrix":
            from .hardware import matrix

            return matrix(config())
        case "inspect":
            return inventory(a.path)
        case "convert":
            if a.task != "classification":
                from .convert_task import migrate

                return migrate(
                    a.source,
                    a.weights,
                    a.destination,
                    a.size,
                    a.task,
                    a.variant,
                    a.device,
                    a.threshold,
                    a.batch if a.batch is not None else 1,
                    a.tracker,
                    a.name,
                    a.p95,
                    cell=a.cell,
                )
            return convert(
                a.source,
                a.weights,
                a.destination,
                a.size,
                a.mean,
                a.std,
                a.device,
                a.drop,
                a.p95,
                a.batch if a.batch is not None else 8,
            )
        case "release":
            return release(config(), a.tune, a.holdout, a.output, a.image)
        case "compare":
            import numpy as np

            def stages(f):
                with np.load(f, allow_pickle=False) as data:
                    return dict(data)

            if len(a.files) < 2:
                raise ValueError("provide at least two ordered stage archives")
            return compare([stages(f) for f in a.files])
        case "score":
            return getattr(quality, a.metric)(**read(a.data))
        case "gallery":
            quality.gallery(a.bundle, a.directory)
        case "capacity":
            return capacity(
                [row for f in a.trials for row in read(f)], a.fps, a.latency
            )
        case "stress" | "replay":
            req = read(a.requests)
            return profile(
                a.url,
                req["failures"] if isinstance(req, dict) else req,
                a.concurrency,
                a.repeats,
                a.pid,
            )
        case "studio":
            from .studio import build

            build(a.root, a.monitor).launch(
                server_name="127.0.0.1",
                server_port=a.port,
                share=False,
                show_error=True,
                theme=__import__("gradio").themes.Soft(
                    primary_hue="teal", neutral_hue="slate"
                ),
                css=".gradio-container{max-width:1220px!important;margin:auto} h1{letter-spacing:-.04em}",
            )
        case "gateway":
            import uvicorn

            from .rollout import gateway

            uvicorn.run(
                gateway(
                    a.stable,
                    a.candidate,
                    a.percent,
                    a.shadow,
                    max_disagreement=a.max_disagreement,
                    candidate_version=a.candidate_version,
                ),
                host="127.0.0.1",
                port=a.port,
            )
        case "chart":
            from .fleet import chart

            chart(config(), a)
        case "triton-config":
            from .fleet import triton

            print(triton(config(), read(a.schema), a.batch))
