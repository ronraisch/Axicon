"""Run from the repository root with two public recordings as arguments."""

import asyncio
import json
import sys
from pathlib import Path

import yaml

from axicon import Camera, Config
from axicon.video_runtime import Runner

sys.path.insert(0, str(Path("examples/video").resolve()))


async def main():
    c = Config.model_validate(
        yaml.safe_load(Path("examples/video/axicon.yaml").read_text())
    )
    reference = {}
    for n in [1, 2, 4, 8]:
        for rep in range(3):
            c.video.streams = {
                f"cam{i}": Camera(uri=sys.argv[1 + i % 2]) for i in range(n)
            }
            c.video.max_frames = 120
            seq = {k: [] for k in c.video.streams}

            async def capture(row, seq=seq):
                items = seq[row["stream"]]
                assert row["index"] == len(items)
                assert row["result"]["seen"] == len(items) + 1
                items.append(row["result"]["regions"])

            stats = await Runner(c, capture).run()
            for i, items in enumerate(seq.values()):
                assert (
                    len(items) == 120 and reference.setdefault(i % 2, items) == items
                ), (
                    n,
                    i,
                    len(items),
                    [
                        (j, a, b)
                        for j, (a, b) in enumerate(zip(items, reference.get(i % 2, [])))
                        if a != b
                    ][:5],
                )
            print(json.dumps(dict(n=n, rep=rep, **stats)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
