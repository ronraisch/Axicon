"""Single-user Studio release coordinator. All model work runs in child processes."""

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import Field

from . import Config, Request, Strict
from .organization import read, resolve
from .research import digest


class Recipe(Strict):
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{0,39}$")
    source: str
    weights: str
    task: Literal[
        "detection", "segmentation", "tracking", "dense", "classification"
    ] = "segmentation"
    cell: int | None = Field(default=None, ge=0)
    variant: str | None = None
    device: Literal["cpu", "cuda"] = "cpu"
    reference_cells: list[int] = []
    replace_literals: dict[str, str] = {}
    reference_root: str | None = None
    sample: str | None = None
    suite: str | None = None
    size: tuple[int, int] | None = None
    catalog: str | None = None
    answers: str | None = None
    remote: str | None = None
    threshold: float = Field(default=0.5, ge=0, le=1)
    p95: int = Field(default=120000, gt=0)
    min_rate: float = Field(default=0, ge=0)
    threads: int = Field(default=2, ge=1, le=64)


def prepare(root, filename):
    from .studio import local

    path = local(root, filename)
    if not path.is_file():
        raise ValueError("Choose a reviewed ship.yaml under the workspace")
    p = Recipe.model_validate(read(path))
    for key in [
        "source",
        "weights",
        "reference_root",
        "sample",
        "suite",
        "catalog",
        "answers",
    ]:
        value = getattr(p, key)
        if key == "source" and value.startswith("torchvision.models."):
            from .registry import builders

            if value not in {v[0] for v in builders().values()}:
                raise ValueError("Unknown registered source")
            continue
        if value:
            file, sep, attr = (
                value.partition(":") if key == "source" else (value, "", "")
            )
            full = local(root, path.parent / file)
            if not full.exists():
                raise ValueError(f"Missing {key} under workspace")
            setattr(p, key, str(full) + sep + attr)
    if bool(p.catalog) != bool(p.answers):
        raise ValueError("Select both catalog and answers")
    if (
        p.sample
        and not p.source.startswith("torchvision.models.")
        and (p.task != "detection" or not Path(p.source).is_dir())
    ):
        raise ValueError("Sample capture needs a detection package")
    if sum(map(bool, (p.suite, p.reference_cells, p.sample))) != 1:
        raise ValueError("Choose reference_cells or a frozen suite or a sample")
    if p.reference_cells and (
        p.task != "segmentation" or not p.source.endswith(".ipynb") or p.cell is None
    ):
        raise ValueError("Notebook capture needs a single-mask prediction cell")
    if not p.reference_cells and p.replace_literals:
        raise ValueError("Overrides require fresh notebook capture")
    if p.task == "tracking" and not p.size and not p.sample:
        raise ValueError("Specify tracking size")
    if p.source.endswith(".ipynb"):
        from .intake import entry

        entry(p.source, original_weight(p), p.cell)
    return p


def original_weight(p):
    from .convert_task import one

    names = [k for k, v in p.replace_literals.items() if v == Path(p.weights).name]
    return one(names, "checkpoint replacement") if names else p.weights


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False))


def convert(p, suite):
    from .convert_task import migrate

    cases = json.loads((suite / "suite.json").read_text())
    if not cases:
        raise ValueError("Empty research suite")
    size = p.size
    if p.task == "tracking" and p.sample:
        size = tuple(cases[0]["size"])
    if p.task != "tracking":
        win = cases[0]["request"]["window"]
        size = size or (win["height"], win["width"])
    if p.task == "classification":
        from .research import convert as classifier

        classifier(p.source, p.weights, "service", size, device=p.device, batch=1)
    else:
        migrate(
            p.source,
            p.weights,
            "service",
            size,
            p.task,
            variant=p.variant,
            device=p.device,
            threshold=p.threshold,
            name=p.name,
            cell=p.cell,
            notebook_weights=original_weight(p),
        )
    import yaml

    c = Config.model_validate(read("service/axicon.yaml"))
    c.name = p.name
    c.cpu_threads = p.threads
    c.resources["cpu"] = str(p.threads)
    if p.catalog:
        plans = resolve(c, read(p.catalog), read(p.answers))
        target = plans["integration"]["config"]
        if target["device"] != p.device:
            raise ValueError("Profile and device disagree")
        c.cpu_threads = min(c.cpu_threads, int(target["resources"]["cpu"]))
        c.resources = target["resources"]
    Path("service/axicon.yaml").write_text(
        yaml.safe_dump(c.model_dump(mode="json", exclude_none=True))
    )


def child(action, run):
    p = Recipe.model_validate_json((run / "plan.json").read_text())
    suite = Path(p.suite) if p.suite else run / "fixtures"
    if action == "convert":
        return convert(p, suite)
    c = Config.model_validate(read("axicon.yaml"))
    if action == "repo":
        from .organization import commission

        save(
            run / "repo.json",
            commission(
                c, read(p.catalog), read(p.answers), run / "operational", p.remote
            ),
        )
        return
    c.amqp = None
    c.sources = {"local": str(suite)}
    if action == "serve":
        import socket

        import uvicorn

        from .service import create_app

        server = uvicorn.Server(uvicorn.Config(create_app(c), log_level="warning"))

        def watch():
            sys.stdin.read()
            server.should_exit = True

        threading.Thread(target=watch, daemon=True).start()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            (run / "port").write_text(str(sock.getsockname()[1]))
            server.run(sockets=[sock])
        return
    from .certify import certify

    endpoint = None if c.video else (run / "url").read_text()
    rate, limit = p.min_rate, p.p95
    if p.catalog:
        sla = resolve(
            Config.model_validate(read("axicon.yaml")), read(p.catalog), read(p.answers)
        )["integration"]["sla"]
        rate = max(rate, sla["minRate"])
        limit = min(limit, sla["p95"])
    certify(c, suite, "local", run / "reports", rate, limit, endpoint)


def kill(proc):
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(8)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc and proc.stdin:
        proc.stdin.close()


def overlay(run):
    import base64
    import io

    import numpy as np
    from PIL import Image
    from pycocotools.mask import decode

    folder = run / "fixtures"
    item = json.loads((folder / "suite.json").read_text())[0]
    mask = decode(item["expected"]["masks"][0]["mask"]).astype(bool)
    image = np.array(Image.open(folder / "r1/input.png"))
    image[mask] = image[mask] * 0.45 + np.array([204, 255, 52]) * 0.55
    preview = Image.fromarray(image)
    preview.thumbnail((660, 440))
    data = io.BytesIO()
    preview.save(data, format="JPEG", quality=88)
    return base64.b64encode(data.getvalue()).decode("ascii")


class Shipper:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = threading.Lock()
        self.proc = None
        atexit.register(self.stop)

    def stop(self):
        kill(self.proc)
        self.proc = None
        return "Preview stopped. Reports and package retained."

    def ship(self, filename):
        if not self.lock.acquire(False):
            raise RuntimeError("Another shipment is running")
        candidate = None
        try:
            p = prepare(self.root, filename)
            base = (self.root / "shipments").resolve()
            if not base.is_relative_to(self.root):
                raise ValueError("Invalid output path")
            base.mkdir(exist_ok=True)
            run = Path(tempfile.mkdtemp(prefix=p.name + "-", dir=base))
            save(run / "plan.json", p.model_dump())
            research_file = Path(p.source.split(":")[0])
            provenance = {
                "source_sha256": digest(research_file)
                if research_file.is_file()
                else None,
                "weights_sha256": digest(p.weights),
                "reference_cells": p.reference_cells,
                "cell": p.cell,
                "overrides": p.replace_literals,
            }
            save(run / "provenance.json", provenance)
            env = {
                **os.environ,
                "OMP_NUM_THREADS": str(p.threads),
                "MALLOC_ARENA_MAX": "1",
                "MALLOC_TRIM_THRESHOLD_": "0",
                "MPLBACKEND": "Agg",
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            for k in (
                "AXICON_STAGE",
                "AMQP_URL",
                "PYTHONPATH",
                "AXICON_DASH_PASSWORD",
                "AXICON_DASH_USER",
            ):
                env.pop(k, None)

            def command(args, cwd=run, live=False):
                with (run / "build.log").open("ab") as log:
                    cmd = [sys.executable, *args]
                    opts = dict(cwd=cwd, env=env, stdout=log, stderr=log)
                    if live:
                        return subprocess.Popen(cmd, stdin=subprocess.PIPE, **opts)
                    subprocess.run(cmd, timeout=1800, check=True, **opts)

            def step(tag, cwd=run, live=False):
                return command(["-m", "axicon.ship", tag, str(run)], cwd, live)

            def progress(stage, **details):
                info = {
                    "stage": stage,
                    "run": str(run.relative_to(self.root)),
                    **details,
                }
                save(run / "status.json", info)
                return info

            yield progress("Research baseline")
            suite = Path(p.suite) if p.suite else run / "fixtures"
            if not p.suite:
                command(
                    ["-m", "axicon.ship_reference", str(run / "plan.json"), str(suite)]
                )
            yield progress("Convert inference")
            step("convert")
            service = run / "service"
            yield progress("Package service")
            command(["-c", "from axicon.cli import main;main()", "package"], service)
            image = service / "image"
            cfg = Config.model_validate(read(image / "axicon.yaml"))
            if cfg.native and cfg.native.wheel:
                command(
                    [
                        "-m",
                        "pip",
                        "install",
                        "--no-deps",
                        "--no-index",
                        "--target",
                        str(run / "vendor"),
                        cfg.native.wheel,
                    ],
                    image,
                )
                env["PYTHONPATH"] = str(run / "vendor")
            cases = json.loads((suite / "suite.json").read_text())
            if not cases:
                raise ValueError("Empty replay")
            url = None
            if not cfg.video:
                req = Request.model_validate(
                    {
                        **cases[0]["request"],
                        "model_version": cfg.version,
                        "request_id": "studio",
                    }
                )
                save(run / "request.json", req.model_dump(mode="json", by_alias=True))
                yield progress("Start FastAPI")
                candidate = step("serve", image, True)
                with httpx.Client(trust_env=False, timeout=2) as client:
                    for _ in range(1200):
                        if candidate.poll() is not None:
                            raise RuntimeError("Service startup failed")
                        if (run / "port").exists() and (
                            port := (run / "port").read_text()
                        ).isdigit():
                            url = f"http://127.0.0.1:{int(port)}"
                            try:
                                if client.get(url + "/ready").is_success:
                                    break
                            except httpx.HTTPError:
                                pass
                        time.sleep(0.25)
                    else:
                        raise TimeoutError("Service readiness exceeded five minutes")
                    for path in [
                        "/live",
                        "/metrics",
                        "/dashboard",
                        "/dashboard/status",
                        "/openapi.json",
                    ]:
                        client.get(url + path).raise_for_status()
                (run / "url").write_text(url)
            yield progress("Verify research parity")
            step("verify", image)
            report = json.loads((run / "reports/local/comparison.json").read_text())
            if not report["passed"]:
                raise ValueError("Parity gate failed")
            if digest(image / cfg.weights) != provenance["weights_sha256"] or (
                research_file.is_file()
                and digest(research_file) != provenance["source_sha256"]
            ):
                raise ValueError("Research changed during replay")
            repo = None
            if p.catalog:
                yield progress("Generate Git repo and CI")
                step("repo", service)
                repo = json.loads((run / "repo.json").read_text())["commit"]
                operational = run / "operational"
                for stage in ("integration", "production"):
                    preview = run / "review" / stage
                    (preview / "component").mkdir(parents=True)
                    (preview / "integrations").mkdir()
                    for item in (
                        "component/axicon.yaml",
                        "answers.yaml",
                        "catalog.yaml",
                        ".gitlab-ci.yml",
                        "render.py",
                    ):
                        shutil.copyfile(operational / item, preview / item)
                    command(
                        [
                            "render.py",
                            stage,
                            f"example.invalid/{p.name}:{repo[:12]}-{stage}",
                        ],
                        preview,
                    )
                    if (preview / f"integrations/{stage}.json").read_bytes() != (
                        operational / f"integrations/{stage}.json"
                    ).read_bytes():
                        raise ValueError(
                            "Rendered contract differs from committed contract"
                        )
                    for asset in (image / cfg.weights, *image.glob("wheels/*.whl")):
                        if digest(asset) != digest(
                            operational / "component" / asset.relative_to(image)
                        ):
                            raise ValueError("Release assets differ from replay")
            if candidate and candidate.poll() is not None:
                raise RuntimeError("Preview exited")
            self.stop()
            self.proc = candidate
            candidate = None
            yield progress(
                "Ready",
                url=url,
                commit=repo,
                report=report,
                provenance=provenance,
            )
        except Exception as e:
            if "run" in locals():
                progress("Blocked", reason=type(e).__name__)
                with (run / "build.log").open("a") as log:
                    print(f"{type(e).__name__}: {e}", file=log)
                raise RuntimeError(
                    f"{type(e).__name__} · see {run.relative_to(self.root)}/build.log"
                ) from e
            raise
        finally:
            kill(candidate)
            self.lock.release()


if __name__ == "__main__":
    child(sys.argv[1], Path(sys.argv[2]))
