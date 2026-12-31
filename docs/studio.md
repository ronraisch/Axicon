# Axicon Studio and research handoff

Use Python 3.12 and install the SDK from this checkout. The Studio environment is separate from inference images. Install compatible Torch and torchvision builds for your target. The optional extras are studio for Gradio, LibCST and metrics, video for file and stream ingestion, experiments for MLflow, telemetry for OTLP, mot for TrackEval, gallery for FiftyOne and triton for the client. Use tracking instead of video for tracking deployments. Install the Axicon wheel on your approved index before building generated images.

~~~sh
pip install -e '.[studio,video,experiments,telemetry]'
axicon studio --root /path/to/workspace
~~~

Run install-skill in a new research repository only. The SDK checkout already includes it. Studio binds to loopback on port 7860. Use an isolated environment and a workspace containing only approved projects. Evaluation imports Python and runs subprocesses. File path checks do not sandbox research code. Do not expose the UI or rollout gateway to untrusted users. Disable external integrations for restricted environments. Keep comparison bundles, signed URLs, private outputs and checkpoints outside source control.

## Ship this model

Choose **Ship** for a prepared project. Studio selects a unique ship.yaml automatically. Expand **Review the run plan** before running any profile. The [SAM exercise](../examples/ship/README.md) includes a profile, setup and an end-to-end browser test.

A successful image run leaves a local API, dashboard and schema links. An unsuccessful run stops the candidate and retains earlier working previews. Inspect shipments/<run>/status.json and build.log locally. Use the recorded request.json against the local /v1/predict endpoint. Stage-specific manifests under review/ use placeholder image tags. Production credentials and remote deployment belong in protected CI.

## Choose a workflow

For an existing detector, segmenter, optical flow model or tracker, open **Vision tasks**. Start with [the notebook case](../examples/notebook/README.md) or [the supported package examples](../benchmarks/tasks/README.md). Set the source, weights, task, size and an unused destination. A notebook cell number is zero-based. Review the generated service and certify it with independent evidence. For a classifier follow the section below.

To prepare the operational repository use the הפעלה tab. Confirm the project path from Import points at the converted service. Load the [sample catalog](../examples/organization/catalog.yaml) from within the workspace, preview the contracts and check both namespaces before creating a local repo. See [release prerequisites](operations.md).

## Import and evaluate a classifier

1. Select a research folder under the workspace and scan it. LibCST inventories forward methods and weight files without importing training scripts. Review ambiguous choices. Automatic extraction targets a top-level Torch classifier with a zero-argument constructor, a strict state_dict and one output tensor of logits or log probabilities. Code and static dependencies must fit one file. For dynamic imports, constructor flags or custom transforms that the converter cannot preserve, extract a reviewed adapter. See [SRCNN](../benchmarks/srcnn/README.md).
2. Enter height, width and normalization. Raw input is CHW uint8 in the declared channel order. Axicon divides by 255 and uses channel-wise mean and std. If exactly one positional literal Normalize call exists it can infer both. Verify the transform, color space and class mapping. Supply memory and CPU limits in the service YAML before testing. The UI uses percentage points. A drop of 0.5 points maps to max_drop 0.005.
3. Use the original research evaluator to prepare separate NPZ files with allow_pickle disabled. Both contain pixels[N,C,H,W] and labels[N] of zero-based integer class IDs. Holdout also contains normalized[N,C,H,W] float32 and scores[N,K] from the original program. Split by subject, scene or recording and keep a final independent set for research claims. The release command detects identical pixel arrays across splits. It cannot detect shared subjects or correlated crops.
4. Choose Evaluate. For video, select an existing video service and its search YAML. For classifiers the equivalent terminal workflow is below. The output folder must be new. Replace the placeholder image name before deployment.

~~~sh
axicon inspect research
axicon convert research/main.py:Net research/model.pt service --size 28 28
cd service
axicon validate
axicon matrix
axicon release ../tune.npz ../holdout.npz --image registry.example.org/team/model:v1
~~~

The classifier gate compares the extracted preprocessing and scores to the original with absolute tolerance 1e-4 and checks class IDs. A mismatch aborts before packaging. Candidate selection uses tuning data, accuracy and batch P95, then rechecks the selected model on held-out examples. Selecting ONNX triggers an additional comparison of the stripped adapter in generated projects. The image context contains its own config, selected weights, requirements, Containerfile and SHA-256 manifest. Build and test it in isolation. The default local source resolves relative to the service directory. Set mounted data paths before release. The image is not pushed or deployed by Studio.

## Compare and debug

Open release/comparison.npz. All three panels share the sample and zoom. Next hard example ranks classification mistakes, disagreements and confidence and removes identical input bytes. For custom pixel or video adapters supply a bundle with pixels[N,C,H,W] and optional research, service, optimized score matrices. For each panel name, append _mask for binary masks[N,H,W] and _shapes for an array of JSON strings. Each string encodes a list of objects with xyxy, polygon or trail coordinates in input pixels. Differences between overlays use absolute RGB differences. Scores are reported separately. Producing these custom overlays is adapter-owned. Video tuning does not retain raw frames automatically.

Use axicon compare source.npz service.npz accelerated.npz for ordered per-stage arrays. Compare raw pixels, crop, resize, normalization, inference, inverse transform and NMS in pipeline order. Shapes, dtype and the first absolute discrepancy are reported. Supply fixed-shape matched boxes before comparing unordered predictions.

## Evaluation contracts

Run axicon score METRIC input.json. JSON keys match the Python arguments in axicon.quality. Inspect examples in tests/test_lab.py. Segmentation is binary. OBB AP is single-class, score-ordered all-points AP at one IoU. Validate against your benchmark protocol before using it for release gates.

| Metric | Input fields | Library or reduction |
|---|---|---|
| classification | scores, labels | TorchMetrics accuracy, macro F1 and AUROC when all classes occur |
| detection | pred, truth lists of boxes and labels, predictions include scores | TorchMetrics with COCOeval xyxy AP and average recall |
| oriented | pred, truth lists with image and polygon, scores as score, threshold | Shapely polygon overlap, recall by area and AP |
| segmentation | pred, truth masks | TorchMetrics binary IoU and Dice |
| retrieval | similarities, relevant, k | TorchMetrics recall and mAP |
| events | pred and truth interval pairs, hours, threshold | SciPy temporal matching, recall, delay and false alarms/hour |
| tracking | data containing the TrackEval sequence dictionary | TrackEval HOTA, IDF1, MOTA and ID switches |

Use quality.slices(rows, keys, scorer) for reviewed samples grouped by sensor, area or scene. Unreviewed rows must be marked reviewed=false. Do not treat missing annotations as negatives. For FiftyOne use axicon gallery release/comparison.npz private-directory only when pixel export is approved. This creates local PNG copies. Apply your own retention policy.

## Live measurements, experiments and delivery

- Set MLFLOW_TRACKING_URI to an approved server or SQLite URI and install experiments. Classifier release and video tuning log selected settings, scalar metrics, the offline report and provenance summary. Keep trials and image manifests with the release. This integration does not upload fixture arrays or checkpoints. Review report content before enabling remote logging.
- Set OTEL_EXPORTER_OTLP_ENDPOINT on workers with telemetry installed. Use AXICON_CUDA_TIMING=1 for CUDA input, forward and output event timing. It synchronizes CUDA and can reduce throughput. Grafana panels include stage percentiles and DCGM GPU, memory and decoder metrics when the cluster exports them with matching pod labels.
- Plan uses measured trials and 20% reserve. Run axicon capacity a/trials.json b/trials.json --fps 240 --latency 150. Estimates assume independent replicas and no shared bottleneck. Use sustained load before provisioning. The matrix command runs model warmups on the attached device and reports unmeasured or excluded targets. It cannot benchmark remote GPU hardware.
- Start axicon gateway http://127.0.0.1:8080 http://127.0.0.1:8081 --shadow 10 --percent 0. Both arguments are service roots. The local proxy on port 8090 serves HTTP pixel requests. Shadow requests are bounded to 16 active tasks. After reviewing evidence choose a percentage for a new run. Canary requests call stable first and then the candidate. Automatic rollback disables candidate calls after a rolling window of 50 attempts with over 5% errors or disagreement exceeding --max-disagreement (fraction, default 1). Disagreement is class ID inequality or exact detection-list inequality. Both upstreams must be free of external side effects. This is a single-process routing decision, not a cluster rollback. State resets on restart.
- Studio --monitor reads /status from a video worker or gateway. The gateway keeps up to 1,000 request IDs in memory and up to 100 failed payloads. Use unique IDs. POST /labels/REQUEST_ID?class_id=3 for delayed classification truth. Precision and recall refer to the labeled subset. Confidence shifts compare halves of the recent window. They do not imply accuracy.
- Run axicon stress http://127.0.0.1:8090 requests.json --concurrency 8 --repeats 10 --pid PID. Requests are a JSON array of pixel metadata. PID refers to a local worker. RSS trend is a heuristic requiring at least 30 samples and 32 MiB growth. Save /failures privately and use axicon replay http://127.0.0.1:8080 failures.json against an isolated destination.

## Serving infrastructure

Use axicon chart --image IMAGE --output chart, helm lint chart and helm template component chart. Helm values can override image and replica count for stateless workers. The ordinary deploy command still works without Helm. Charts use fixed resource names derived from config. Set --secret and --pvc as needed. Install monitoring CRDs and configure your Grafana sidecar. Use --shards N with independent video streams. Sorted camera IDs are partitioned round-robin with Recreate and one replica per partition. Sharding rejects synchronized cameras and shared file sinks. Drain the old fleet before changing camera sets or shard count. There is no distributed lease, fencing or automatic migration.

For an ONNX model deployed on Triton, axicon triton-config schema.json --batch 8 prints a server config for a model with a dynamic leading batch axis. Example schema follows.

~~~json
{"pixels":{"dtype":"FP32","dims":[1,28,28]},"scores":{"dtype":"FP32","dims":[10]}}
~~~

Serve the model in Triton separately. Set engine to triton, batch to 1, capacity to the allowed in-flight RPC count and TRITON_URL to its gRPC address. Multiple image workers issue concurrent single-sample RPCs so the server can batch them. Do not apply this policy to temporal state. Validate names, versions, dtype and shapes against the actual server before rollout.
