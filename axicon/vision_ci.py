"""Protected GitLab job. Tune on independent scenes, certify a packaged winner."""

from contextlib import contextmanager
from pathlib import Path
import json, os, subprocess, sys, tempfile
from statistics import median
import yaml
from . import Config
from .aitune_ci import check_split
from .organization import manifests, read, resolve
from .research import digest


def profiles(v):
    p = v.profile
    yield p
    if v.candidates:
        yield from v.candidates
        return
    yield p.model_copy(
        update=dict(long_edge=max(32, p.long_edge // 2), frames=max(1, p.frames // 2))
    )
    if v.task != "embedding":
        yield p.model_copy(update=dict(max_tokens=max(1, p.max_tokens // 2)))
    yield p.model_copy(update=dict(concurrency=min(64, p.concurrency * 2)))
    server = p.server or v.target.server
    if server:
        yield p.model_copy(
            update=dict(
                server=server.model_copy(
                    update=dict(utilization=server.utilization * 0.9)
                )
            )
        )
        yield p.model_copy(
            update=dict(
                server=server.model_copy(
                    update=dict(sequences=max(1, server.sequences // 2))
                )
            )
        )


def select(v, measure, report):
    best = None
    for index, p in enumerate(profiles(v)):
        row = {"profile": p.model_dump(mode="json", exclude_none=True), "runs": []}
        report.append(row)
        try:
            runs = row["runs"]
            for _ in range(3):
                r = measure(p)
                if not r["passed"]:
                    raise ValueError("failed replay")
                runs.append(r)
            if len({run["suite_sha256"] for run in runs}) != 1 or (
                index
                and runs[0]["suite_sha256"] != report[0]["runs"][0]["suite_sha256"]
            ):
                raise ValueError("suite changed")
            rate = row["rate"] = median(r["service_per_s"] for r in runs)
            if not index:
                baseline = rate
            if best is None or (rate >= baseline * 1.03 and rate > best[0]):
                best = (rate, p)
        except (
            ValueError,
            subprocess.CalledProcessError,
            subprocess.TimeoutExpired,
        ) as e:
            row["failure"] = type(e).__name__
            if not index:
                raise
    return best[1]


def pod(*args, **kw):
    return subprocess.run(["podman", *args], check=True, text=True, timeout=1800, **kw)


@contextmanager
def network(v, key):
    server = v.profile.server or v.target.server
    net = "none"
    if not server or v.target.triton_secret:
        net = os.environ[key + "_NETWORK"]
        if (
            net in ("host", "none", "")
            or not net.replace("-", "").replace("_", "").isalnum()
        ):
            raise ValueError("use a restricted Podman network")
    if not server:
        yield ["--network", net] + (
            ["--env", "AXICON_VLM_KEY"] if v.target.secret else []
        )
        return
    folder = (
        Path(os.environ[key + "_MODELS"]).resolve(strict=True) / server.pvc
    ).resolve(strict=True)
    if not folder.is_relative_to(Path(os.environ[key + "_MODELS"]).resolve()):
        raise ValueError("invalid model mount")
    cid = pod(
        "run",
        "-d",
        "--network",
        net,
        "--device",
        "nvidia.com/gpu=all",
        "--cpus",
        str(server.cpu),
        "--memory",
        str(server.memory_gi) + "g",
        "--shm-size",
        "2g",
        "-v",
        f"{folder}:/models:ro",
        "--env",
        "HF_HUB_OFFLINE=1",
        "--env",
        "VLLM_NO_USAGE_STATS=1",
        server.image,
        *server.args(v.target.model, v.task == "embedding"),
        capture_output=True,
    ).stdout.strip()
    try:
        pod(
            "exec",
            cid,
            "python",
            "-c",
            """import time,urllib.request
for _ in range(120):
 try:
  urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=2)
  break
 except OSError:time.sleep(4)
else:raise SystemExit(1)""",
        )
        yield ["--network", "container:" + cid]
    finally:
        pod("rm", "-f", cid)


def compare(stage, image, rate, latency):
    if (
        stage not in ("integration", "production")
        or os.getenv("CI_COMMIT_REF_PROTECTED") != "true"
    ):
        raise ValueError("protected stage required")
    key = "AXICON_" + stage.upper()
    suite = Path(os.environ[key + "_SUITE"]).resolve(strict=True)
    tuning = Path(os.getenv(key + "_TUNING", suite / "tuning")).resolve()
    c = Config.model_validate(read("component/axicon.yaml"))
    v = c.vision
    if v.target.secret:
        if not os.environ.get(key + "_VLM_KEY"):
            raise ValueError("missing stage credential")
    report = Path("reports", stage)
    report.mkdir(parents=True, exist_ok=True)
    info = dict(trials=[], passed=False, endpoint=v.endpoint)
    original = v.profile
    with tempfile.TemporaryDirectory() as temp:
        out = Path(temp)

        def run(profile, root, tag, gate):
            v.profile = profile
            file = out / "axicon.yaml"
            file.write_text(
                yaml.safe_dump(c.model_dump(mode="json", exclude_none=True))
            )
            mounts = [] if gate else ["-v", f"{file}:/app/axicon.yaml:ro"]
            flags = ["--device", "nvidia.com/gpu=all"] if c.device == "cuda" else []
            path = out / stage / "comparison.json"
            path.unlink(missing_ok=True)
            with network(v, key) as net:
                env = os.environ.copy()
                if c.engine == "triton":
                    env["TRITON_URL"] = env[key + "_TRITON_URL"]
                    net = [*net, "--env", "TRITON_URL"]
                if v.target.secret:
                    env["AXICON_VLM_KEY"] = env[key + "_VLM_KEY"]
                pod(
                    "run",
                    "--rm",
                    *net,
                    *flags,
                    "--userns=keep-id",
                    "--user",
                    f"{os.getuid()}:{os.getgid()}",
                    "--env",
                    "CI_COMMIT_SHA",
                    "--cpus",
                    c.resources["cpu"],
                    "--memory",
                    c.resources["memory"].replace("Gi", "g"),
                    *mounts,
                    "-v",
                    f"{root}:/fixtures:ro",
                    "-v",
                    f"{out}:/reports:rw",
                    tag,
                    "axicon",
                    "certify",
                    "/fixtures",
                    "--stage",
                    stage,
                    "--output",
                    "/reports",
                    "--min-rate",
                    rate if gate else "0",
                    "--p95",
                    latency if gate else "1e12",
                    env=env,
                )
            result = json.loads(path.read_text())
            if not result["passed"] or result["suite_sha256"] != digest(
                root / "suite.json"
            ):
                raise ValueError("invalid evidence")
            return result

        try:
            winner = original
            if (tuning / "suite.json").exists():
                check_split(suite, tuning, c.video)
                if not c.video:

                    def ids(folder):
                        return {
                            ref["image_id"]
                            for case in read(folder / "suite.json")
                            for ref in [case["request"], case["request"].get("pair")]
                            if ref
                        }

                    if ids(suite) & ids(tuning):
                        raise ValueError("calibration pair overlaps evaluation")
                winner = select(
                    v, lambda p: run(p, tuning, image, False), info["trials"]
                )
            else:
                info["fallback"] = "no calibration suite"
            v.profile = winner
            if winner != original:
                trial = image + "-vlm"
                try:
                    (out / "axicon.yaml").write_text(
                        yaml.safe_dump(c.model_dump(mode="json", exclude_none=True))
                    )
                    pod(
                        "build",
                        "--pull=never",
                        "--build-arg",
                        "BASE=" + image,
                        "-t",
                        trial,
                        "-f",
                        "-",
                        str(out),
                        input="ARG BASE\nFROM ${BASE}\nCOPY axicon.yaml /app/axicon.yaml\n",
                    )
                    run(winner, suite, trial, True)
                    pod("tag", trial, image)
                except (
                    ValueError,
                    subprocess.CalledProcessError,
                    subprocess.TimeoutExpired,
                ) as exc:
                    info["fallback"] = type(exc).__name__
                    winner = original
            if winner == original:
                run(original, suite, image, True)
            plan = resolve(c, read("catalog.yaml"), read("answers.yaml"))[stage]
            plan["config"] = c.model_dump(mode="json", exclude_none=True)
            Path(f"manifests/{stage}.yaml").write_text(
                yaml.safe_dump_all(manifests(plan, image))
            )
            for ext in ("json", "html"):
                name = "comparison." + ext
                (report / name).write_bytes((out / stage / name).read_bytes())
            info.update(
                passed=True, selected=winner.model_dump(mode="json", exclude_none=True)
            )
        finally:
            (report / "vision.json").write_text(
                json.dumps(info, indent=2, allow_nan=False)
            )


if __name__ == "__main__":
    compare(*sys.argv[1:])
