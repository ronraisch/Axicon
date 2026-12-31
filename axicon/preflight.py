"""Fetch representative, versioned windows without modifying deployment policy."""

from dataclasses import asdict
import json
from pathlib import Path
from . import Request
from .fetch import Stats, FetchError
from .pixels import Pixels


async def check(c, paths, strict, report):
    reader = Pixels(c)
    rows = []
    ok = True
    try:
        for path in paths:
            r = Request.model_validate_json(Path(path).read_text())
            if (
                r.model_version != c.version
                or r.source not in c.sources
                or (r.window.height, r.window.width) != c.size
            ):
                raise ValueError("sample must match deployed version, source and size")
            if not c.sources[r.source].startswith(("https://", "http://")):
                continue
            stats = Stats()
            row = dict(source=r.source, area=r.window.width * r.window.height)
            try:
                await reader.fetcher.read(reader.client, r, stats)
                if stats.smallest_failure:
                    row["suggested_split_at_pixels"] = stats.largest_success + 1
                    if strict:
                        ok = False
            except FetchError as exc:
                row.update(error=exc.reason, retryable=exc.retryable)
                ok = False
            rows.append(row | asdict(stats))
    finally:
        await reader.close()
    missing = sorted(
        {s for s, url in c.sources.items() if url.startswith(("http://", "https://"))}
        - {row["source"] for row in rows}
    )
    result = json.dumps(dict(samples=rows, untested_sources=missing), indent=2)
    print(result)
    if report:
        Path(report).write_text(result + "\n")
    return ok and not (strict and missing)
