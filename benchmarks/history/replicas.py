import concurrent.futures
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import httpx


def main():
    root = Path(__file__).resolve().parents[2]
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        stack.callback(os.chdir, Path.cwd())
        os.chdir(tmp)
        for name in ["algorithm.py", "request.json", "axicon.yaml"]:
            shutil.copy(root / "example" / name, name)
        runpy.run_path(str(root / "example/demo.py"))
        run(stack)


def run(stack):

    url = "http://127.0.0.1:3100"

    def start(i):
        env = {
            **os.environ,
            "AXICON_LOKI_URL": url,
            "AXICON_NAMESPACE": "vision",
            "HOSTNAME": f"brightness-746f8c-{i}",
            "PYTHONPATH": str(Path.cwd()),
        }
        for k in ["AXICON_STAGE", "AXICON_LOKI_TOKEN", "AXICON_LOKI_CA", "AMQP_URL"]:
            env.pop(k, None)
        return subprocess.Popen(
            [
                sys.executable,
                "-c",
                'import uvicorn,yaml;from axicon import Config;from axicon.service import create_app;uvicorn.run(create_app(Config(**yaml.safe_load(open("axicon.yaml")))),host="127.0.0.1",port='
                + str(8710 + i)
                + ',log_level="critical")',
            ],
            env=env,
            stdout=stack.enter_context(open("worker" + str(i), "w")),
        )

    def host(i):
        return "http://127.0.0.1:" + str(8710 + i)

    def run(i):
        with httpx.Client(timeout=20) as c:
            for j in range(100):
                try:
                    if c.get(host(i) + "/ready").is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.15)
            barrier.wait()
            times = [time.time()]
            for n in range([114, 87, 65][i]):
                req = json.loads(Path("request.json").read_text())
                req["request_id"] = f"tile-{i + 1}{n:05d}"
                if i == 1 and 44 <= n < 54:
                    req["model_version"] = "other"
                x = c.post(host(i) + "/v1/predict", json=req)
                assert x.status_code == (
                    422 if req["model_version"] == "other" else 200
                )
            return times + [time.time()]

    barrier = threading.Barrier(3, timeout=25)
    procs = []
    try:
        for i in range(3):
            procs.append(start(i))
        with concurrent.futures.ThreadPoolExecutor(3) as ex:
            intervals = list(ex.map(run, range(3)))
        print("intervals", intervals)
        assert max(x[0] for x in intervals) < min(x[1] for x in intervals)
        for p in procs[1:]:
            p.terminate()
            p.wait()
        streams = []
        now = int(time.time())
        for i in range(3):
            lines = Path("worker" + str(i)).read_text().splitlines()
            lines = [l for l in lines if l.startswith("AXICON_EVT1")]
            print(i, len(lines))
            streams.append(
                dict(
                    stream=dict(
                        log_type="application",
                        kubernetes_namespace_name="vision",
                        kubernetes_container_name="worker",
                        kubernetes_pod_name=f"brightness-746f8c-{i}",
                    ),
                    values=[
                        [
                            str(
                                (now - 880 + int(j * 848 / len(lines))) * 10**9
                                + i * 1000000
                            ),
                            json.dumps(dict(message=l)),
                        ]
                        for j, l in enumerate(lines)
                    ],
                )
            )
        r = httpx.post(url + "/loki/api/v1/push", json=dict(streams=streams))
        print(r.status_code, r.text[:120])
        r.raise_for_status()
        base = host(0) + "/dashboard/history"
        params = dict(start=(now - 900) * 1000, end=now * 1000)

        def get(path, **kw):
            r = httpx.get(base + "/" + path, params={**params, **kw})
            r.raise_for_status()
            return r.json()

        s = get("summary")
        print([(p["name"], sum(p["ok"]), sum(p["failed"])) for p in s["pods"]])
        assert sum(sum(p["ok"]) + sum(p["failed"]) for p in s["pods"]) == 266
        page = get("requests")
        items = page["rows"]
        while page["cursor"]:
            page = get("requests", cursor=page["cursor"])
            items += page["rows"]
        assert len(set(x["id"] for x in items)) == 266
        assert (
            len(get("requests", pod="brightness-746f8c-1", outcome="failed")["rows"])
            == 10
        )
        assert len(get("requests", request_id="tile-200000")["rows"]) == 1
        assert len(get("requests", start=(now - 90) * 1000)["rows"]) < 50
        assert any(x["pod"] == "brightness-746f8c-1" for x in items)
        print(
            "Verified 266 events across three concurrent replicas, two terminated before querying"
        )
        if os.environ.get("AXICON_DEMO_OUTPUT"):
            Path(os.environ["AXICON_DEMO_OUTPUT"]).write_text(
                json.dumps(dict(data=s, items=items))
            )

    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
            p.wait(timeout=10)


if __name__ == "__main__":
    main()
