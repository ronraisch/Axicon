# Axicon

Turn a computer vision algorithm into an inference worker. One model class drives local benchmarking, HTTP and RabbitMQ. Python 3.12+. Early release. Validate your hardware and cluster before production.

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
