# Follow one tile through Axicon

A team sends a request for the bottom-right corner of an image. Its model expects a 128 × 128 window, but only 28 × 28 pixels of the image remain. Should the empty space darken the result?

## 1 · Watch the service answer

Start at the SDK root in an environment with Axicon installed. Use a new directory. The generator creates a seeded 128 × 128 single-band uint16 GeoTIFF.

~~~sh
axicon init corner
cd corner
axicon validate
axicon benchmark -n 8
axicon serve
~~~

In another terminal in corner/ run this script. It keeps the input revision and model version fixed.

~~~python
import json
from pathlib import Path
import httpx

body = json.loads(Path("request.json").read_text())
for x in [0, 100]:
    body["window"].update(x=x, y=x)
    body["request_id"] = f"corner-{x}"
    response = httpx.post("http://127.0.0.1:8080/v1/predict", json=body)
    response.raise_for_status()
    print(x, response.json()["mean"])
~~~

The first mean is about 32,828. The second falls to about 1,544. The model averages all 16,384 slots even when only 784 hold source pixels.

~~~mermaid
sequenceDiagram
    participant C as Caller
    participant W as Worker
    participant S as Image streamer
    participant M as Model
    C->>W: Image ID, revision, window
    W->>W: Validate version, size and capacity
    W->>S: Read 128 × 128 at (100,100)
    S-->>W: Padded pixels and validity mask
    W->>M: Stack transformed items
    M-->>W: One output per item
    W-->>C: JSON and request ID
~~~

## 2 · Decide how to treat missing pixels

Here the intended result is the mean of the **valid** pixels only. Replace algorithm.py in the generated single-band project. Pass the mask alongside the values so that two batched requests can never overwrite each other's validity information.

~~~python
import numpy as np
from axicon import VisionModel

class Model(VisionModel):
    def preprocess(self, tile):
        values = tile.pixels[0].astype(np.float32)
        return np.stack([values, tile.valid.astype(np.float32)])

    def predict_batch(self, x):
        values, valid = x[:, 0], x[:, 1]
        total = (values * valid).sum(axis=(1, 2), dtype=np.float64)
        count = valid.sum(axis=(1, 2))
        return {"mean": total / np.maximum(count, 1), "count": count}

    def postprocess(self, outputs, tile):
        n = int(outputs["count"])
        return {"mean": float(outputs["mean"]) if n else None, "valid_pixels": n}
~~~

Stop the first server, run `axicon validate` and restart `axicon serve`. Repeat the requests, printing response.json() to inspect counts. Expect 16,384 and 784 valid pixels respectively. The second mean should now be about 32,264. Verify it independently.

~~~python
import rasterio

with rasterio.open("data/v1/test.tif") as dataset:
    print(dataset.read(1)[100:, 100:].mean())
~~~

An entirely out-of-bounds direct raster read fails. The crop server can instead return a fully invalid fragment. A window inside the raster with only NoData can reach the model. Here we return null for the latter. Choose that policy with consumers before shipping.

## 3 · Change the transport

For the same project run `axicon crops --source nfs --max-pixels 4096` in another terminal. Add the entry below to axicon.yaml, replacing the existing sources block. The extra source is an HTTP alias.

~~~yaml
sources:
  nfs: data
  pixels: http://127.0.0.1:8081/window
fetch:
  pixels:
    split_at_pixels: 4097
    max_concurrency: 4
~~~

~~~sh
python -c 'import json; r=json.load(open("request.json")); r["source"]="pixels"; print(json.dumps(r))' > crop.json
axicon validate --request crop.json --strict-fetch --report fetch.json
axicon benchmark --request crop.json -n 8
~~~

Four 64 × 64 reads fit the 4,096-pixel limit exactly. The split threshold is inclusive. A threshold of 4,096 would split each of those four requests again. The model still sees one complete tile. Compare the first mean with the local result.

~~~mermaid
flowchart TD
    W["128 × 128 request"] --> A["Top left"]
    W --> B["Top right"]
    W --> C["Bottom left"]
    W --> D["Bottom right"]
    A --> J["Assemble pixels and validity"]
    B --> J
    C --> J
    D --> J
    J --> M["One model input"]
~~~

Stop both servers when finished. See [measured tradeoffs](../benchmarks/parallel_fetch.md) before raising concurrency. The limit applies per source and worker process.
