# Axicon

Turn a computer vision algorithm into an inference worker. One model class drives local benchmarking, HTTP and RabbitMQ. Python 3.12+. Early release. Validate your hardware and cluster before production.

## Research handoff · 0.6

[Start with a messy notebook · עברית](examples/notebook/README.md) · [Deployment decisions and setup](docs/operations.md) · [CPU comparisons](benchmarks/tasks/README.md)

Use `axicon inspect` to scan notebooks without running cells. Convert a reviewed single-mask prompt call or a supported package protocol for detection, segmentation, dense optical flow or tracking. Use `axicon commission` to create a dedicated Git repository with integration contracts, GitLab CI and an authenticated OpenShift dashboard. The generated pipeline requires platform setup and independent reference fixtures.

## Axicon Studio

From this checkout, use a trusted local workspace with reviewed model code.

```sh
pip install -e '.[studio,video]'
axicon studio --root /path/to/workspace
```

Open http://127.0.0.1:7860 to scan research, extract a compatible classifier, evaluate it against independent fixtures, compare outputs and plan capacity. Launch with `--monitor http://127.0.0.1:8090` to follow a local rollout. Studio runs project code with your permissions. Keep it private.

[Studio manual](docs/studio.md) · [Classifier reproduction](benchmarks/mnist/README.md) · [SRCNN pixel parity](benchmarks/srcnn/README.md) · [CI template](ci/classifier.yml)

## Video inference

Run a recorded input with the bundled example from a checkout.

```sh
pip install -e '.[video]'
export CAMERA_1=/absolute/path/to/recording.mp4
cd examples/video
axicon validate
axicon video --output results.jsonl
```

Start a project with `axicon init my-video --video`. See the [video guide](docs/video.md) for live sources, `optimize-video`, tracking and deployment. Review [measured CPU throughput](benchmarks/video-results/README.md), the [research migration workflow](.agents/skills/research-to-axicon/SKILL.md) and the [library review and researcher roadmap in Hebrew](docs/researcher-roadmap.md).

## First working service

From a checkout, install the SDK in a virtual environment. Use a trusted private package index for deployed images. The distribution name is axicon-serving. The import and CLI are axicon.

~~~sh
python -m pip install .
axicon init demo
cd demo
axicon validate
axicon benchmark
axicon serve
~~~

From a second terminal in demo/

~~~sh
curl -fsS http://localhost:8080/v1/predict -H 'Content-Type: application/json' --data-binary @request.json
curl -fsS http://localhost:8080/metrics
~~~

The starter includes a real GeoTIFF, sample request, deterministic synthetic splits, model, container recipe and a local agent skill. Replace synthetic data before evaluating a research model.

| Path | Install from SDK checkout | Scaffold | Implement |
|---|---|---|---|
| NumPy / classical CPU | pip install . | axicon init filters | predict_batch(x) |
| PyTorch CPU | pip install '.[torch,cpu]' | axicon init classifier --backend torch | load_model(weights) |
| PyTorch CUDA | pip install '.[torch]' | axicon init detector --backend cuda | same model, CUDA-enabled PyTorch required |
| ONNX CPU | pip install '.[cpu]' | set engine to onnx and weights to model.onnx | one tensor input |
| Triton gRPC | pip install '.[triton]' | set engine to triton and batch to 1 | TRITON_URL, numeric version, input pixels |

Install the appropriate PyTorch build for your hardware first. No silent CUDA fallback. External Triton owns dynamic batching. For GPU workers set device to cuda. Axicon requests one nvidia.com/gpu in the Deployment for local CUDA.

## Have an agent migrate a research directory

Run **axicon install-skill** at the research repo root. It refuses to overwrite an existing skill. Then ask the agent:

> Use $research-to-axicon to extract the validated inference path into inference/. Preserve my research tree. Ask only about unresolved deployment constraints and quality tradeoffs. Show parity results and the benchmark before packaging.

[Read the complete workflow](.agents/skills/research-to-axicon/SKILL.md). It is an agent instruction set, not an automatic execution of untrusted notebooks.

## Model contract

~~~python
from axicon import VisionModel

class Model(VisionModel):
    def predict_batch(self, x):
        return {"brightness": x.mean(axis=(1, 2, 3))}
~~~

Override preprocess(tile) for the exact training normalization. Default is float32 CHW. tile.valid is a boolean HW mask, true inside valid data. Model outputs are a dictionary of finite tensors with a leading batch dimension. PyTorch modules return a dict of tensors from forward. Override postprocess(outputs, tile) to decode one item into a JSON dict. Return tile-local coordinates. Do not store mutable request state in model fields. The runtime uses worker threads.

## Settings

See [minimal YAML](example/axicon.yaml) and [request](example/request.json). Paths are relative to the process working directory even when using --config. Useful optional keys:

~~~yaml
engine: torch
device: cpu
weights: weights.pt
size: [1024, 1024]
bands: [1, 2, 3]
dtype: uint16
batch: 4
capacity: 8
wait_ms: 3
timeout: 30
resources: {cpu: "2", memory: 4Gi}
p95_ms: 200
max_drop: 0.005
sources:
  nfs: /data
  archive: s3://bucket/prefix
  pixels: https://pixels.internal/window
  custom: plugin:organization
amqp: [tiles.v1, results.v1]
~~~

Use only required sources. Batch is a ceiling. Capacity limits simultaneous requests. Budget buffers including raw tiles, masks, converted inputs, batch copies and activations. Timeout is per fetch or inference wait, not a hard deadline on native kernels. Tune CPU thread limits to your pod. Run one worker process per replica.

## Connectors and messaging

* NFS and S3 expect immutable ROOT/revision/image_id raster objects (TIFF, COG, JPEG, JPEG 2000, PNG, WebP). Use the exact file name including extension, no slash. Use GDAL credentials from deployment secrets. Window coordinates start at top left. Edge padding is masked. Each raster thread reuses one dataset handle.
* HTTP sends image_id, revision, window and bands as JSON to a configured endpoint. Return X-Revision and little-endian contiguous CHW bytes. Optional X-Mask u8 appends a one-byte validity plane. Set AXICON_TOKEN_PIXELS for the pixels source. Use a custom connector for different wire protocols.
* Register a trusted connector wheel in pyproject.toml under [project.entry-points."axicon.pixels.v1"] with organization = "org_pixels:Connector". Constructor takes (config, shared_httpx_client). Implement async read(self, request) returning axicon.Tile(pixels, valid) and optional async aclose(). Verify revision, payload size and deadlines. See test_plugin.
* For RabbitMQ pre-create both queues, dead-letter policy and credentials in AMQP_URL. Omit amqp for HTTP only. Use the same JSON over either interface. Publish confirmed results before ACK. Invalid messages are rejected. Retryable execution failures produce an error envelope. Consumers must deduplicate by request_id and model_version. No exactly-once guarantee.
* HTTP binds locally by default. Use a trusted network and an authenticated gateway. No public Route or embedded authentication is created.

## Optimize and ship

~~~sh
axicon optimize tune.npz holdout.npz
axicon --config release/axicon.yaml benchmark -n 128
axicon --config release/axicon.yaml package
axicon --config release/axicon.yaml deploy --image registry.example/team/model:v1 --secret axicon-runtime --pvc rasters > openshift.yaml
~~~

Or run **AXICON_IMAGE=registry.example/team/model:v1 sh /path/to/Axicon/ci/release.sh** in the model project. Start with fresh output paths. See [GitLab template](ci/model.yml). No image push or live rollout happens implicitly.

Use scene-disjoint NPZ files with pixels (NCHW), optional valid (NHW bool) and numeric labels. Default gate checks exact JSON equality, including floats. For realistic models implement evaluate(self, predictions, labels) returning a nonempty dict of higher-is-better scores in [0,1]. Include all required strata, fail on missing labels. max_drop is absolute per score. Optimization searches available batch sizes and, for torch, torch.compile and CPU ONNX export. Select fastest passing candidate under compute P95, then check holdout. Repeated microbenchmarks include pre/postprocessing. The separate benchmark measures local fetching and scheduling on a repeated request, excluding network and broker. Review trials.json and holdout.json. Run on target hardware. TensorRT engine generation and automatic promotion are outside this release.

Package copies the model module, weights and optional repeated --include relative files. Include package initializers, model helpers and external ONNX tensor files explicitly. Review requirements.txt and image/ before build. Publish the SDK wheel to your trusted internal index first. Provide a compatible base with private index configuration and CUDA if required. Never put credentials into YAML. Set nfs to /data for PVC use. The local demo data is intentionally excluded.

~~~sh
podman build -f image/Containerfile -t registry.example/team/model:v1 image
podman push registry.example/team/model:v1
oc apply --dry-run=server -f openshift.yaml
oc apply -f openshift.yaml
oc rollout status deployment/my-vision
~~~

Use the configured component name for rollout. Roll back with oc rollout undo deployment/my-vision. Keep model and configuration together. Monitoring assumes Prometheus Operator CRDs, namespace scraping and a Grafana dashboard sidecar watching grafana_dashboard=1 with a default Prometheus datasource. Use --no-monitor without CRDs. Check /ready, /live, /metrics, scrape availability, requests by status, stage P95, batch sizes and inflight requests. Grafana and Prometheus are not installed by Axicon.

## Verification

~~~sh
pip install '.[test,torch]'
pytest -q
pip wheel --no-deps . -w dist
~~~

Set AXICON_TEST_RABBIT to a disposable broker for the live test. CUDA test runs when available. Stubs cover Triton protocol and HTTP connectors. Live S3, Triton, GPU throughput, image builds and OpenShift rollout require your environment. GitLab CI runs the broker test and builds the wheel. The SDK does not perform image-wide NMS, georeferencing or durable job orchestration.

## 0.2 hardware and streaming

[Benchmark results and test procedure](benchmarks/README.md)

Set gpu to auto (default), V100, L4, A100 or H100 for local CUDA torch. A pinned profile validates the device name and compute capability. Scheduling is the cluster's responsibility. Use the appropriate node labels or resource class for your cluster. No custom GPU kernels. PyTorch owns automatic mixed precision and compilation. Run optimize on each target separately, starting from eager fp32 with a representative evaluator. No quantization or accuracy relaxation by default.

| Target | SM | Candidates with default FP32 reference |
|---|---|---|
| V100 | 70 | Eager FP32 and FP16 AMP. Requires a build listing sm_70. Avoid CUDA 13 toolchain builds. TensorRT support ends at 10.4. |
| A100 | 80 | Eager FP32, torch.compile, FP16 and BF16 AMP |
| L4 | 89 | Same as A100, benchmark separately |
| H100 | 90 | Same as A100, benchmark separately |

Run AXICON_TEST_GPU=H100 pytest -q tests/test_hardware.py on a real runner, changing H100 to the required target. For remote Triton, validate the hardware on the server. Set cpu_threads to pin intra-op threads. Zero derives a ceiling from CPU requests and affinity and lets optimize try smaller thread counts for eager PyTorch and ORT. Torch intra-op settings are process-wide. Use one model per worker.

References: [NVIDIA compute capability](https://developer.nvidia.com/cuda/gpus), [legacy GPUs](https://developer.nvidia.com/cuda/gpus/legacy), [TensorRT hardware lifetime](https://docs.nvidia.com/deeplearning/tensorrt/10.x.x/architecture/architecture-overview.html), [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html).

### Serve windows from a storage source

~~~sh
axicon crops --source nfs --port 8081
~~~

Use another worker with a matching size, dtype and bands. Add a source named pixels with value http://127.0.0.1:8081/window and send requests using source pixels. The crop process opens storage only. For protected access configure AXICON_CROP_TOKEN on the server and AXICON_TOKEN_PIXELS on the client. Use a trusted TLS gateway outside loopback.

Each reader thread holds one dataset handle and at most one cached decoded frame for sequential codecs. decode_cache_mb defaults to 16 per thread, raster_workers defaults to 4. Account separately for decoder scratch memory, GDAL caches and queued tiles. Use zero cache for isolated crops. Large files and TIFFs stay windowed. Prefer tiled COG for repeated remote random access. Local roots include read-only NFS mounts. S3 uses the GDAL credential chain. Different endpoint settings require separate worker environments or separate crop services.

## 0.3 resilient pixel API

Inference always receives the full configured pixel window. Only the HTTP connector subdivides a read. Every child keeps image_id, revision, band order and absolute pixel offsets. No geographic transform or per-fragment inference. The source must support arbitrary positive subwindow sizes. No overlap is required for raw pixels. Do not apply this to an API that independently normalizes each crop.

~~~yaml
sources:
  imagery: https://pixels.internal/window
fetch:
  imagery:
    split_at_pixels: 1048576
    max_concurrency: 4
    max_depth: 8
    max_requests: 256
    attempt_seconds: 5
    retries: 1
    ambiguous_depth: 3
    size_statuses: [413]
timeout: 30
~~~

The example threshold is inclusive. At 1024 × 1024 the connector requests four 512 × 512 windows. For an API permitting up to and including 1048576 pixels set 1048577. Omit split_at_pixels for reactive mode. Pixel count is width times height, independent of band count. The parent still needs to fit worker memory.

* Split before sending a window that reaches the threshold. Otherwise split on HTTP 413. Add a specific status to size_statuses only if the source reliably uses it for size errors. Odd dimensions retain the remainder. Single rows or columns split in two.
* A dropped response, read timeout, or 500/502/504 can have other causes. Try smaller windows with a bounded depth. Set ambiguous_depth to 0 to disable that fallback. A single smaller probe runs first on ambiguous errors to limit outage fan-out. A successful smaller probe informs subsequent siblings only within the same parent. Never persist a guessed limit across images.
* Connection failures, 408, 429 and 503 use bounded backoff. Respect Retry-After for 429 and 503, with per-source cooldown. Authentication, missing image, revision mismatch, malformed payload or exhausted budgets terminate the read. No partial result reaches the model. timeout covers the whole fetch. max_requests includes retries. Failure envelopes carry the stage, reason and retryable flag when available.
* The Grafana panel uses axicon_pixel_events_total grouped by source and event. No identifiers or credentials in labels.

### Commission a source

On a test endpoint, exercise representative full windows with the production dtype and channels. The validation command sends real HTTP reads. Do not intentionally overload a production service. To simulate a limit locally use axicon crops --source nfs --max-pixels 262144 and point the worker at http://127.0.0.1:8081/window.

~~~sh
axicon validate --request request*.json --strict-fetch --report fetch.json
~~~

The GitLab model template and ci/release.sh use this check. Provide a matching sample per HTTP source. Strict mode blocks promotion on an untested HTTP source, an unsuccessful fetch or a reactive split, even if assembly succeeded. Planned splits pass. Inspect suggested_split_at_pixels (largest successful area plus one), use a conservative value across samples and rerun. This is a tested recommendation, not a measured exact API maximum. Investigate ambiguous failures before changing a policy. No automatic YAML edits. Plain axicon validate stays offline.

### 0.3.1 parallel HTTP windows

Set fetch.<source>.max_concurrency from 1 to 100 (default 4). A worker shares one semaphore per configured source across HTTP and RabbitMQ, including unsplit reads and retry attempts. Planned and size-triggered splits run concurrently. An ambiguous disconnect or 5xx probes a smaller child before scheduling siblings. A fully failed request cancels outstanding sibling tasks. The timeout covers queueing, backoff and assembly. The permit covers the full response stream, never a recursive descent or retry sleep. Monitor axicon_pixel_inflight by source and axicon_pixel_events_total for throttling.

The cap is per worker process and source key. Two aliases to one URL have independent limits. Three replicas with one worker each and limit 4 can have 12 outstanding client reads. Allow for rollout surge and other consumers. Use an upstream gateway for a hard fleet-wide ceiling. This is a concurrency limit, not a rate limit. Server-side work may continue after a client disconnects.

Start at 4 on latency-bound sources. Benchmark a smaller value on CPU-bound sources or if tail latency rises. See [the benchmark](benchmarks/parallel_fetch.py) and [measurements](benchmarks/parallel_fetch.md).
