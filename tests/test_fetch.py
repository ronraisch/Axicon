import asyncio, json
import httpx
import numpy as np
import pytest
from axicon import Config, Request, FetchPolicy
from axicon.fetch import Fetcher, FetchError, Stats


def case(h=7, w=11, **opts):
    cfg = Config(
        name="test",
        version="1",
        size=[h, w],
        sources={"api": "https://example.invalid/window"},
        bands=[2, 1],
        entrypoint="algorithm:Brightness",
        fetch={"api": opts},
    )
    req = Request(
        request_id="test",
        source="api",
        model_version="1",
        revision="r1",
        image_id="frame",
        window=dict(x=13, y=17, width=w, height=h),
    )
    return cfg, req


def response(req, limit=16, code=413):
    body = json.loads(req.content)
    assert (
        body["revision"] == "r1"
        and body["image_id"] == "frame"
        and body["bands"] == [2, 1]
    )
    w = body["window"]
    if w["width"] * w["height"] > limit:
        if code == "reset":
            raise httpx.RemoteProtocolError("disconnected")
        return httpx.Response(code)
    y, x = np.indices((w["height"], w["width"]), dtype="uint16")
    x += w["x"]
    y += w["y"]
    return httpx.Response(
        200,
        headers={"X-Revision": "r1", "X-Mask": "u8"},
        content=np.stack([y, x]).tobytes() + ((x + y) % 2 == 0).tobytes(),
    )


def read(c, r, handler, stats):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await Fetcher(c).read(client, r, stats)

    return asyncio.run(run())


@pytest.mark.parametrize("shape", [(7, 11), (1, 23), (19, 1), (8, 8)])
@pytest.mark.parametrize("code", [413, 500, 502, 504, "reset"])
def test_recovery(shape, code):
    c, r = case(*shape)
    stats = Stats()
    tile = read(c, r, lambda req: response(req, 5, code), stats)
    y, x = np.indices(shape)
    np.testing.assert_array_equal(tile.pixels, np.stack([y + 17, x + 13]))
    np.testing.assert_array_equal(tile.valid, (x + y) % 2 == 0)
    assert stats.splits and stats.largest_success <= 5


def test_threshold():
    c, r = case(8, 8, split_at_pixels=64)
    stats = Stats()
    read(c, r, response, stats)
    assert stats.calls == 4 and stats.splits == 1 and stats.smallest_failure is None


@pytest.mark.parametrize(
    "code,calls", [(400, 1), (401, 1), (403, 1), (404, 1), (429, 2), (503, 2), (500, 4)]
)
def test_outage(code, calls):
    c, r = case(64, 64)
    stats = Stats()
    with pytest.raises(FetchError):
        read(
            c, r, lambda req: httpx.Response(code, headers={"Retry-After": "0"}), stats
        )
    assert stats.calls == calls


@pytest.mark.parametrize(
    "options,reason",
    [(dict(max_requests=3), "request_budget"), (dict(max_depth=1), "split_limit")],
)
def test_limits(options, reason):
    c, r = case(64, 64, **options)
    with pytest.raises(FetchError, match=reason):
        read(c, r, response, Stats())


def test_partial_error():
    c, r = case(8, 8, split_at_pixels=64)
    stats = Stats()

    def handler(req):
        if stats.calls == 3:
            return httpx.Response(200, headers={"X-Revision": "old"})
        return response(req)

    with pytest.raises(FetchError, match="revision_mismatch"):
        read(c, r, handler, stats)
    assert stats.calls == 3


def test_deadline():
    c, r = case(64, 64)
    c.timeout = 0.02

    async def slow(req):
        await asyncio.sleep(3)

    with pytest.raises(FetchError, match="deadline"):
        read(c, r, slow, Stats())


def test_preflight(tmp_path, monkeypatch):
    from axicon.preflight import check

    c, r = case(8, 8)
    req = tmp_path / "request.json"
    req.write_text(r.model_dump_json(by_alias=True))
    report = tmp_path / "fetch.json"
    old = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: old(transport=httpx.MockTransport(response))
    )
    assert not asyncio.run(check(c, [req], True, report))
    suggested = json.loads(report.read_text())["samples"][0][
        "suggested_split_at_pixels"
    ]
    assert suggested == 17
    c.fetch["api"] = FetchPolicy(split_at_pixels=suggested)
    assert asyncio.run(check(c, [req], True, report))
