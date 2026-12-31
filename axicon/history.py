"""OpenShift Logging integration. No caller-supplied LogQL or destination."""

import base64
import json
import os
import re
import ssl
import time
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from fastapi import Depends, HTTPException, Response
from fastapi.responses import HTMLResponse

MARK = "AXICON_EVT1"
PAGE_SIZE = 100


def emit(c, event):
    if not os.getenv("AXICON_LOKI_URL"):
        return
    record = {**event, "version": c.version}
    encoded = base64.urlsafe_b64encode(
        json.dumps(record, separators=(",", ":")).encode()
    ).decode()
    outcome = "failed" if event["failed"] else "ok"
    try:
        print(
            MARK,
            c.name,
            os.getenv("AXICON_STAGE", "local"),
            outcome,
            "rid=" + event["id"].encode().hex(),
            "body=" + encoded,
            flush=True,
        )
    except OSError:
        pass


def decode(line):
    body = re.search(r"body=([A-Za-z0-9_=-]+)", line)
    if not body:
        raise ValueError("Missing event")
    return json.loads(base64.urlsafe_b64decode(body[1]))


def client():
    url = os.environ["AXICON_LOKI_URL"].rstrip("/")
    parsed = urlsplit(url)
    headers = {}
    verify = True
    if parsed.scheme == "https":
        ca = os.getenv("AXICON_LOKI_CA")
        verify = ssl.create_default_context(cafile=ca)
        path = os.getenv("AXICON_LOKI_TOKEN")
        if path:
            headers["Authorization"] = "Bearer " + Path(path).read_text().strip()
    elif (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost", "::1")
        or os.getenv("AXICON_LOKI_TOKEN")
    ):
        raise ValueError("HTTPS required")
    return httpx.AsyncClient(
        base_url=url + "/loki/api/v1/",
        headers=headers,
        verify=verify,
        timeout=15,
        trust_env=False,
    )


def selector(name, pod="", outcome="", request_id=""):
    namespace = os.environ["AXICON_NAMESPACE"]
    stage = os.getenv("AXICON_STAGE", "local")
    if not re.fullmatch("[a-z0-9.-]+", namespace) or not re.fullmatch(
        "[a-z0-9-]+", stage
    ):
        raise ValueError("Invalid scope")
    if pod and not re.fullmatch(re.escape(name) + r"-[a-z0-9.-]+", pod):
        raise HTTPException(422, "Invalid pod")
    match = '="' + pod + '"' if pod else '=~"' + name + '-.*"'
    query = f'{{log_type="application",kubernetes_namespace_name="{namespace}",kubernetes_container_name="worker",kubernetes_pod_name{match}}} |= "{MARK} {name} {stage} '
    if outcome:
        query += outcome + " "
    query += '"'
    if request_id:
        query += ' |= "rid=' + request_id.encode().hex() + ' "'
    return query


async def query(**params):
    try:
        async with client() as session:
            r = await session.get("query_range", params=params)
            r.raise_for_status()
            result = r.json()
            if result["status"] != "success" or result.get("warnings"):
                raise ValueError("Incomplete query")
            return result["data"]["result"]
    except (httpx.HTTPError, KeyError, OSError, ValueError) as e:
        raise HTTPException(
            502,
            "Log query unavailable or incomplete. Check the logging gateway, permissions and time range.",
        ) from e


def window(start, end):
    if (
        start <= 0
        or not 1000 <= end - start <= 7 * 86400000
        or end > int(time.time() * 1000) + 60000
    ):
        raise HTTPException(
            422, "Choose a past interval between one second and seven days."
        )


async def summary(name, start, end):
    window(start, end)
    # Equal non-overlapping bins, including the first millisecond and excluding end.
    count = next(n for n in range(60, 0, -1) if (end - start) % n == 0)
    width = (end - start) // count
    prefix = selector(name)
    pattern = (
        f"{MARK} {name} {os.getenv('AXICON_STAGE', 'local')} (?P<ax_result>ok|failed) "
    )
    expr = f"sum by (kubernetes_pod_name, ax_result) (count_over_time({prefix} | regexp `{pattern}` [{width}ms]))"

    first = end - (count - 1) * width
    series = await query(
        query=expr,
        start=(first - 1) * 1000000,
        end=end * 1000000,
        step=str(width / 1000),
    )
    pods = {}
    for item in series:
        labels = item["metric"]
        key = labels["kubernetes_pod_name"]
        group = labels["ax_result"]
        if group not in ("ok", "failed"):
            continue
        row = pods.setdefault(key, dict(name=key, ok=[0] * count, failed=[0] * count))
        for t, v in item["values"]:
            index = round((float(t) * 1000 - first + 1) / width)
            if 0 <= index < count:
                row[group][index] += int(float(v))
    return dict(
        component=name,
        start=start,
        end=end,
        width=width,
        first=first,
        pods=list(pods.values()),
    )


async def records(name, start, end, pod="", outcome="", request_id="", cursor=""):
    window(start, end)
    if outcome not in ("", "ok", "failed") or len(request_id) > 120:
        raise HTTPException(422, "Invalid filter")
    upper = end * 1000000
    if cursor:
        if (
            not cursor.isdecimal()
            or len(cursor) > 20
            or not start * 1000000 < int(cursor) <= upper
        ):
            raise HTTPException(422, "Invalid cursor")
        upper = int(cursor)
    streams = await query(
        query=selector(name, pod, outcome, request_id),
        start=start * 1000000,
        end=upper,
        limit=PAGE_SIZE + 1,
        direction="backward",
    )
    results = []
    for stream in streams:
        for ts, line, *_ in stream["values"]:
            try:
                row = decode(line)
                results.append(
                    dict(**row, pod=stream["stream"]["kubernetes_pod_name"], ts=ts)
                )
            except (ValueError, TypeError, KeyError) as exc:
                raise HTTPException(
                    502, "Unrecognized or truncated history record"
                ) from exc
    results.sort(key=lambda x: int(x["ts"]), reverse=True)
    next_page = ""
    if len(results) > PAGE_SIZE:
        pivot = results[PAGE_SIZE]["ts"]
        results = [r for r in results if int(r["ts"]) > int(pivot)]
        if not results:
            raise HTTPException(
                409, "Too many simultaneous events. Select a pod or request ID."
            )
        next_page = str(int(pivot) + 1)
    return dict(rows=results, cursor=next_page)


def routes(app, c, check):
    opts = dict(dependencies=[Depends(check)], include_in_schema=False)

    @app.get("/dashboard/history", response_class=HTMLResponse, **opts)
    def page():
        from .history_ui import fleet_page

        return fleet_page(False)

    @app.get("/dashboard/history/summary", **opts)
    async def overview(start: int, end: int, response: Response):
        response.headers["Cache-Control"] = "no-store"
        return await summary(c.name, start, end)

    @app.get("/dashboard/history/requests", **opts)
    async def requests(
        start: int,
        end: int,
        response: Response,
        pod: str = "",
        outcome: str = "",
        request_id: str = "",
        cursor: str = "",
    ):
        response.headers["Cache-Control"] = "no-store"
        return await records(c.name, start, end, pod, outcome, request_id, cursor)
