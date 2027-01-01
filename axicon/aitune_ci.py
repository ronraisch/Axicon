"""GitLab compare job for GPU services. Run on the protected runner host."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

import yaml

from .aituning import eligible
from .research import digest

# Keep runner, worker and tuned image on the same torch build.
DEPS = """ARG BASE
FROM ${BASE}
USER 0
RUN python -m pip list --format=freeze > /tmp/pins && python -m pip install --no-cache-dir -c /tmp/pins 'aitune==0.8.0' && python -m pip check && rm /tmp/pins
USER 10001
"""
DEPLOY = """ARG BASE
FROM ${BASE}
COPY model.ait manifest.json /opt/axicon-tuned/
ENV AXICON_AITUNE_DIR=/opt/axicon-tuned
"""


def faster(base, candidate):
    if (
        len(base) != 3
        or len(candidate) != 3
        or not all(r["passed"] for r in base + candidate)
    ):
        return False
    if len({r["suite_sha256"] for r in base + candidate}) != 1:
        raise ValueError("suite changed between replays")
    return median(r["service_per_s"] for r in candidate) >= 1.03 * median(
        r["service_per_s"] for r in base
    )


def check_split(suite, calibration, video):
    if video:
        from .video_formats import recording

        if digest(recording(suite)) == digest(recording(calibration)):
            raise ValueError("same video in both suites")
        return

    def ids(root):
        cases = json.loads((root / "suite.json").read_text())
        return {case["request"]["image_id"] for case in cases}

    if ids(suite) & ids(calibration):
        raise ValueError("shared image IDs across suites")


def compare(stage, image, min_rate, p95):
    if stage not in ("integration", "production"):
        raise ValueError(stage)
    config = yaml.safe_load(Path("component/axicon.yaml").read_text())
    if not eligible(config):
        raise ValueError("AITune requires an eligible target")
    suite = Path(os.environ[f"AXICON_{stage.upper()}_SUITE"]).resolve(strict=True)
    calibration = Path(
        os.getenv(f"AXICON_{stage.upper()}_TUNING", suite / "tuning")
    ).resolve()
    report = Path("reports", stage)
    report.mkdir(parents=True, exist_ok=True)
    info = dict(
        passed=False,
        selected="original",
        gpu=config["gpu"],
        max_drop=config["max_drop"],
        stage=stage,
    )
    run = [
        "podman",
        "run",
        "--rm",
        "--network",
        "none",
        "--userns=keep-id",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--device",
        "nvidia.com/gpu=all",
        "--env",
        "CI_COMMIT_SHA",
        "--cpus",
        config["resources"]["cpu"],
        "--memory",
        config["resources"]["memory"].replace("Gi", "g"),
    ]

    def invoke(*args, **kwargs):
        return subprocess.run(list(args), check=True, **kwargs)

    def replay(tag, folder, rate, latency):
        folder.mkdir(parents=True, exist_ok=True)
        invoke(
            *run,
            "-v",
            f"{suite}:/fixtures:ro",
            "-v",
            f"{folder.absolute()}:/reports:rw",
            tag,
            "axicon",
            "certify",
            "/fixtures",
            "--stage",
            stage,
            "--output",
            "/reports",
            "--min-rate",
            str(rate),
            "--p95",
            str(latency),
        )
        return json.loads((folder / stage / "comparison.json").read_text())

    with tempfile.TemporaryDirectory(prefix="axicon-") as temp:
        work = Path(temp)
        artifacts = work / "artifacts"
        artifacts.mkdir()
        builder = image + "-builder"
        candidate = image + "-candidate"

        def build(tag, base, recipe):
            invoke(
                "podman",
                "build",
                "--pull=never",
                "--build-arg",
                "BASE=" + base,
                "-t",
                tag,
                "-f",
                "-",
                str(artifacts),
                input=recipe,
                text=True,
            )

        winner = image
        original = work / "original"
        trial = work / "trial"
        try:
            # Invalid gold, broken baseline or wrong hardware must block promotion.
            first = replay(image, original, 0, 1e12)
            info["baseline"] = first
            try:
                info["step"] = "check calibration split"
                tune_hash = digest(calibration / "suite.json")
                if tune_hash == first["suite_sha256"]:
                    raise ValueError("calibration duplicates evaluation suite")
                info["tuning_suite_sha256"] = tune_hash
                check_split(suite, calibration, config.get("video"))
                info["step"] = "install AITune"
                build(builder, image, DEPS)
                info["step"] = "tune"
                invoke(
                    *run,
                    "-v",
                    f"{calibration}:/calibration:ro",
                    "-v",
                    f"{artifacts}:/out:rw",
                    builder,
                    "axicon",
                    "aitune",
                    "/calibration",
                    "--output",
                    "/out",
                )
                info["artifact"] = json.loads((artifacts / "manifest.json").read_text())
                info["step"] = "package"
                build(candidate, builder, DEPLOY)
                info["step"] = "compare"
                base = [first]
                tuned = []
                for i in range(3):
                    tuned.append(replay(candidate, trial, min_rate, p95))
                    if i < 2:
                        base.append(replay(image, original, 0, 1e12))
                info.update(original_runs=base, tuned_runs=tuned)
                if faster(base, tuned):
                    winner = candidate
                else:
                    info["fallback"] = "median throughput gain below 3%"
            except (
                OSError,
                KeyError,
                TypeError,
                ValueError,
                subprocess.CalledProcessError,
            ) as exc:
                info["fallback"] = (
                    str(exc) if isinstance(exc, ValueError) else type(exc).__name__
                )
                failed = trial / stage / "comparison.json"
                if failed.exists():
                    info["last_candidate"] = json.loads(failed.read_text())
            if winner == image:
                replay(image, original, min_rate, p95)
            else:
                invoke("podman", "tag", candidate, image)
                info["selected"] = "aitune"
            info["passed"] = True
        finally:
            folder = (original if winner == image else trial) / stage
            if folder.exists():
                shutil.copytree(folder, report, dirs_exist_ok=True)
            (report / "aitune.json").write_text(
                json.dumps(info, indent=2, allow_nan=False)
            )


if __name__ == "__main__":
    compare(*sys.argv[1:])
