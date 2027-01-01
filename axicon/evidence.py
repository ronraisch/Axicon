"""Release evidence. No media or predictions in default reports."""

import base64
import io
import json
import os
from pathlib import Path

import numpy as np


def regression(report, previous, tolerance=0.1):
    if (
        not 0 <= tolerance < 1
        or report.get("suite_sha256") != previous.get("suite_sha256")
        or not previous.get("passed")
        or any(
            report[k] != previous[k]
            for k in ("stage", "measurement", "component", "task")
        )
    ):
        raise ValueError("incompatible performance baseline")
    changes = {}
    for key in ("service_per_s", "service_p95_ms"):
        old, new = previous[key], report[key]
        if not (0 < old < float("inf") and 0 < new < float("inf")):
            raise ValueError("invalid timing")
        changes[key] = new / old - 1
    report["change_vs_previous"] = changes
    if (
        changes["service_per_s"] < -tolerance - 1e-10
        or changes["service_p95_ms"] > tolerance + 1e-10
    ):
        raise ValueError("performance regression")


def preview(root, case, result):
    from PIL import Image, ImageDraw

    from . import ImageRef

    ref = ImageRef.model_validate(
        {k: case["request"][k] for k in ImageRef.model_fields}
    )
    path = (root / ref.revision / ref.image_id).resolve()
    if not path.is_relative_to(root) or ref.source != "local":
        return ""
    w = ref.window
    with Image.open(path) as src:
        if w.x + w.width > src.width or w.y + w.height > src.height:
            return ""
        base = src.crop((w.x, w.y, w.x + w.width, w.y + w.height)).convert("RGB")
    base.thumbnail((680, 440))

    def render(row):
        tile = base.copy()
        draw = ImageDraw.Draw(tile)
        for key in ("masks", "detections", "tracks"):
            for obj in row.get(key, [])[:100]:
                if "mask" in obj:
                    from pycocotools.mask import decode

                    if obj["mask"]["size"] == [w.height, w.width]:
                        m = Image.fromarray(decode(obj["mask"]) * 110).resize(tile.size)
                        tile.paste((165, 255, 24), (0, 0, *tile.size), m)
                if "xyxy" in obj:
                    box = (
                        np.array(obj["xyxy"]).reshape(2, 2)
                        * tile.size
                        / [w.width, w.height]
                    )
                    draw.rectangle(box.ravel().tolist(), outline="#baff25", width=3)
        return tile

    def png(tile):
        buf = io.BytesIO()
        tile.save(buf, "PNG")
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    a, b = render(case["expected"]), render(result)
    from PIL import ImageChops

    diff = ImageChops.difference(a, b)
    return f"""<section><h3>Research ↔ Service</h3><div style="position:relative;width:fit-content"><img src="{png(a)}"><img style="position:absolute;inset:0;clip-path:inset(0 0 0 50%)" src="{png(b)}"></div>
<input aria-label="Compare overlays" type="range" style="width:{a.width}px" oninput="this.previousElementSibling.lastElementChild.style.clipPath='inset(0 0 0 '+this.value+'%)'">
<details><summary>Rendered overlay difference</summary><img src="{png(diff)}"></details></section>"""


def baseline(summary):
    folder = os.getenv("AXICON_BASELINES")
    if folder:
        previous = json.loads(
            (Path(folder) / summary["stage"] / "comparison.json").read_text()
        )
        regression(summary, previous, float(os.getenv("AXICON_MAX_REGRESSION", ".1")))


if __name__ == "__main__":
    import sys

    p = Path(sys.argv[1])
    row = json.loads(p.read_text())
    try:
        baseline(row)
    except Exception:
        row.update(passed=False, failure="baseline check failed")
        html = p.with_suffix(".html")
        if html.exists():
            html.write_text(
                html.read_text().replace(
                    "<h2>PASS</h2>",
                    "<h2>BLOCKED · Performance baseline check failed</h2>",
                )
            )
        raise
    finally:
        p.write_text(json.dumps(row, indent=2, allow_nan=False))
