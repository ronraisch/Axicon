from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from axicon import live
from axicon.dashboard import mount


def pod(name, ms=12, n=100, errors=0, version="1"):
    return {
        "name": name,
        "ready": True,
        "version": version,
        "ok": [n - errors],
        "failed": [errors],
        "samples": n - errors,
        "p95": ms,
    }


def test_peers():
    a, b, c = pod("a"), pod("b", 150), pod("c", errors=25)
    assert live.compare([a, b, c]) == [b, c, a]
    assert (
        not a["alerts"]
        and b["alerts"][0].startswith("P95")
        and c["alerts"][0].startswith("Errors")
    )
    for x in [pod("d", version="2"), pod("e", n=19), dict(pod("f"), ready=False)]:
        live.compare([a, b, x])
        assert not b["alerts"] and not b["compared"]


def test_window(monkeypatch):
    monkeypatch.setenv("HOSTNAME", "p")
    w = live.Window()
    for t in [999, 1000] + [30000] * 600 + [31000] * 500:
        w.add({"time": t, "ms": 5, "failed": None})
    result = w.snapshot(
        SimpleNamespace(video=None, name="demo", version="1"),
        SimpleNamespace(ready=True, connection=None),
        31,
    )
    assert result["samples"] == 513 and sum(result["ok"]) == 601
    assert result["p95"] == 5 and len(result["rows"]) == 256


def test_auth(monkeypatch):
    monkeypatch.setenv("AXICON_LIVE_DNS", "test.svc")
    monkeypatch.setenv("AXICON_DASH_USER", "user")
    monkeypatch.setenv("AXICON_DASH_PASSWORD", "secret")

    async def unavailable(c):
        raise OSError

    monkeypatch.setattr(live, "collect", unavailable)
    app = FastAPI()
    mount(app, SimpleNamespace(name="svc"), SimpleNamespace())
    client = TestClient(app)
    assert client.get("/dashboard/fleet").status_code == 401
    assert client.get("/snapshot").status_code == 404
    client.auth = ("user", "secret")
    assert client.get("/dashboard/fleet").status_code == 503
    assert "Fleet live" in client.get("/dashboard").text
