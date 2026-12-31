"""Run in isolation with an empty loopback Loki. Faults exist only in this fixture."""

import asyncio
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

HOST = "brightness-live.vision.svc"
AUTH = ("observer", "local-fixture")
LOKI = "http://127.0.0.1:3100"
ADDR = ["127.0.0." + str(i) for i in range(2, 5)]


def worker(i):
    import uvicorn
    import yaml

    from axicon import Config, live
    from axicon.pixels import Pixels
    from axicon.service import create_app

    sys.path.insert(0, os.getcwd())

    async def peers(host):
        assert host == HOST
        return ADDR

    live.discover = peers
    orig = Pixels.read

    async def read(self, r):
        if i == 1 and Path("fault").exists():
            await asyncio.sleep(0.120)
        return await orig(self, r)

    Pixels.read = read
    app = create_app(Config(**yaml.safe_load(Path("axicon.yaml").read_text())))
    uvicorn.run(app, host=ADDR[i], port=8710, log_level="warning")


async def main(out):
    source = Path(__file__).resolve().parents[2] / "example"
    for name in ["algorithm.py", "axicon.yaml", "request.json"]:
        shutil.copy(source / name, name)
    runpy.run_path(str(source / "demo.py"))
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=" + HOST,
            "-addext",
            "subjectAltName=DNS:" + HOST,
            "-keyout",
            "tls.key",
            "-out",
            "tls.crt",
        ],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    procs = []
    hosts = ["http://" + a + ":8710" for a in ADDR]
    logs = []
    try:
        for i, ip in enumerate(ADDR):
            env = dict(
                os.environ,
                AXICON_LIVE_DNS=HOST,
                AXICON_LIVE_BIND=ip,
                AXICON_LIVE_CA=str(Path("tls.crt").resolve()),
                AXICON_LIVE_CERT=os.getcwd(),
                AXICON_LIVE_EXPECTED="3",
                AXICON_DASH_USER=AUTH[0],
                AXICON_DASH_PASSWORD=AUTH[1],
                AXICON_STAGE="integration",
                AXICON_LOKI_URL=LOKI,
                AXICON_NAMESPACE="vision",
                HOSTNAME=f"brightness-746f8c-{i}",
                OPENBLAS_NUM_THREADS="1",
            )
            env.pop("AXICON_LOKI_TOKEN", None)
            log = Path(f"w{i}.log")
            with log.open("w") as fp:
                procs.append(
                    subprocess.Popen(
                        [sys.executable, __file__, str(i)], env=env, stdout=fp
                    )
                )
            logs.append(log.open())
        async with httpx.AsyncClient(trust_env=False, timeout=12) as c:

            async def snap():
                resp = await c.get(hosts[0] + "/dashboard/fleet", auth=AUTH)
                resp.raise_for_status()
                return resp.json()

            for _ in range(150):
                try:
                    d = await snap()
                    if len(d["pods"]) == 3:
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(0.2)
            else:
                raise RuntimeError("Fleet did not converge")
            print("TLS snapshots ready", flush=True)
            request = json.loads(Path("request.json").read_text())
            done = asyncio.Event()
            counts = [0, 0, 0]
            rejected = 0

            async def load(i, k):
                nonlocal rejected
                while not done.is_set():
                    counts[i] += 1
                    q = {**request, "request_id": f"tile-{i}-{counts[i]:06}"}
                    bad = i == 2 and k == 0 and Path("fault").exists()
                    if bad:
                        q["model_version"] = "wrong"
                    r = await c.post(hosts[i] + "/v1/predict", json=q)
                    assert r.status_code == (422 if bad else 200), r.status_code
                    rejected += int(bad)
                    await asyncio.sleep(0.035)

            async def forward():
                while True:
                    streams = []
                    for i, log in enumerate(logs):
                        lines = [
                            l.strip()
                            for l in log.readlines()
                            if l.startswith("AXICON_EVT1 ")
                        ]
                        if lines:
                            now = time.time_ns()
                            streams.append(
                                {
                                    "stream": {
                                        "log_type": "application",
                                        "kubernetes_namespace_name": "vision",
                                        "kubernetes_container_name": "worker",
                                        "kubernetes_pod_name": f"brightness-746f8c-{i}",
                                    },
                                    "values": [
                                        [str(now - len(lines) + j), line]
                                        for j, line in enumerate(lines)
                                    ],
                                }
                            )
                    if streams:
                        (
                            await c.post(
                                LOKI + "/loki/api/v1/push", json={"streams": streams}
                            )
                        ).raise_for_status()
                    if done.is_set():
                        break
                    await asyncio.sleep(0.5)

            tasks = [
                asyncio.create_task(load(i, k)) for i in range(3) for k in range(4)
            ]
            tasks.append(asyncio.create_task(forward()))
            start = time.monotonic()
            timeline = []
            for j in range(30):
                await asyncio.sleep(2)
                d = await snap()
                ts = round(time.monotonic() - start, 2)
                rows = [
                    {k: p[k] for k in ("name", "p95", "n", "error", "alerts")}
                    for p in d["pods"]
                ]
                print(
                    ts,
                    [(p["name"][-1], p["n"], p["p95"], p["alerts"]) for p in rows],
                    flush=True,
                )
                timeline.append({"seconds": ts, "peers": rows})
                if j == 3:
                    Path("fault").touch()
                if j == 10:
                    (out / "live.json").write_text(json.dumps(d))
                    Path("fault").unlink()
            done.set()
            await asyncio.gather(*tasks)
            procs[1].terminate()
            procs[1].wait()
            await asyncio.sleep(1.2)
            partial = await snap()
            assert partial["missing"] == 1
            assert not any(p["alerts"] for p in timeline[2]["peers"])
            assert not any(p["alerts"] for p in timeline[-1]["peers"])
            assert {p["name"][-1] for p in timeline[10]["peers"] if p["alerts"]} == {
                "1",
                "2",
            }
            end = int(time.time()) * 1000
            s = await c.get(
                hosts[0] + "/dashboard/history/summary",
                auth=AUTH,
                params={"start": end - 900000, "end": end},
            )
            s.raise_for_status()
            assert len(s.json()["pods"]) == 3
            report = {
                "requests": counts,
                "rejected": rejected,
                "seconds": ts,
                "missing": partial["missing"],
                "timeline": timeline,
            }
            (out / "report.json").write_text(json.dumps(report, indent=2))
            print("PASS", counts, rejected)
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
        for log in logs:
            log.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        worker(int(sys.argv[1]))
    else:
        out = Path("build/live").resolve()
        out.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            asyncio.run(main(out))
