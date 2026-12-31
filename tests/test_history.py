import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from axicon import history
from axicon.dashboard import mount


def test_history_scope(monkeypatch, capsys):
    c = SimpleNamespace(name="detector", version="7")
    sample = dict(
        id='tile |~ "{}"',
        time=1234,
        ms=2.5,
        failed=None,
        spans={},
        transport="http",
        code=200,
    )
    monkeypatch.delenv("AXICON_LOKI_URL", raising=False)
    history.emit(c, sample)
    assert not capsys.readouterr().out
    monkeypatch.setenv("AXICON_LOKI_URL", "http://localhost:3100")
    monkeypatch.setenv("AXICON_NAMESPACE", "team")
    history.emit(c, sample)
    line = capsys.readouterr().out
    assert history.decode(json.dumps({"message": line})) == dict(sample, version="7")
    assert sample["id"] not in history.selector(c.name, request_id=sample["id"])
    with pytest.raises(HTTPException):
        history.selector(c.name, "other-123")
    with pytest.raises(HTTPException):
        history.window(1, 9 * 86400000)


def test_authenticated_history(monkeypatch):
    monkeypatch.setenv("AXICON_LOKI_URL", "http://localhost:3100")
    monkeypatch.setenv("AXICON_NAMESPACE", "team")
    monkeypatch.setenv("AXICON_STAGE", "integration")
    monkeypatch.setenv("AXICON_DASH_USER", "test")
    monkeypatch.setenv("AXICON_DASH_PASSWORD", "demo")
    app = FastAPI()
    mount(app, SimpleNamespace(name="detector"), None)
    calls = []

    async def fake(**params):
        calls.append(params)
        return []

    monkeypatch.setattr(history, "query", fake)
    with TestClient(app) as client:
        for path in (
            "/dashboard/history",
            "/dashboard/history/summary",
            "/dashboard/history/requests",
        ):
            assert client.get(path).status_code == 401
        auth = ("test", "demo")
        assert client.get("/dashboard/history", auth=auth).status_code == 200
        for pod in ("unrelated", 'detector-a" |= "', "detector-a|b"):
            assert (
                client.get(
                    "/dashboard/history/requests",
                    auth=auth,
                    params=dict(start=1, end=10001, pod=pod),
                ).status_code
                == 422
            )
        assert not calls
        assert (
            client.get(
                "/dashboard/history/summary?start=1&end=60001", auth=auth
            ).json()["pods"]
            == []
        )
        assert 'kubernetes_namespace_name="team"' in calls[0]["query"]
        assert "detector integration" in calls[0]["query"]


def test_cursor_ties(monkeypatch):
    import asyncio
    import base64

    monkeypatch.setenv("AXICON_NAMESPACE", "vision")
    monkeypatch.setattr(history, "PAGE_SIZE", 2)

    def item(ts, n):
        return [
            str(ts),
            "body="
            + base64.urlsafe_b64encode(json.dumps({"id": str(n)}).encode()).decode(),
        ]

    async def fake(**params):
        entries = [item(9000000, 1), item(8000000, 2), item(8000000, 3)]
        return [
            {
                "stream": {"kubernetes_pod_name": "detector-a"},
                "values": [v for v in entries if int(v[0]) < params["end"]],
            }
        ]

    monkeypatch.setattr(history, "query", fake)
    first = asyncio.run(history.records("detector", 1, 10001))
    second = asyncio.run(history.records("detector", 1, 10001, cursor=first["cursor"]))
    assert [x["id"] for x in first["rows"] + second["rows"]] == ["1", "2", "3"]
    assert not second["cursor"]
