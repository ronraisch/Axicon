# Research handoff and release

[Notebook walkthrough](../examples/notebook/README.md) · [Sample catalog](../examples/organization/catalog.yaml) · [Answers](../examples/organization/answers.yaml) · [Evidence](../benchmarks/tasks/README.md)

## Researcher decisions

Start from a reviewed research revision and reproducible environment, approved checkpoint and representative input references. Confirm which inference output a consumer needs. Preserve channel order, normalization, crop vs resize, prompt units, class mapping, thresholds and state resets. For dense flow confirm direction and displacement units. For tracking supply an ordered clip and identity expectations. Resolve only actual ambiguities with the researcher. Record the selected cell separately in migration.json. The nine answers below describe deployment.

In Studio load the catalog in the הפעלה tab and preview the bindings before creating a repository. IDs and exact unique display names both work. Only selected entries are copied. Catalog changes require a reviewed refresh of that snapshot.

|Field|Decision|Example|
|---|---|---|
|team|Owner and support contact|lava|
|target|Pair of OpenShift contexts and namespaces|central|
|source|Pixel or camera source|scenes, shared, mibox or cameras|
|broker|Queue profile or HTTP only for images|הראביט של צוות לאבה|
|budget|Total CPU, memory, replicas and GPU type per replica|small|
|objective|Minimum rate per tested instance and maximum p95 in ms|interactive|
|quality|Permitted drop in a named supervised metric|strict|
|layout|Independent Git history|standalone or submodule|
|dashboard|Publish a TLS Route or keep the page internal|enabled or internal|

## Platform setup

1. Register new endpoints once in a controlled catalog. Keep values in OpenShift Secrets. Use AMQP_URL, AXICON_TOKEN_PIXELS, AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY as appropriate. Use an existing PVC mounted under /data for NFS. Create AXICON_DASH_USER and AXICON_DASH_PASSWORD in the dashboard secret for either mode. Provision separate queues, permissions, Secrets and network access in each namespace. Check the GPU product label against actual nodes.
2. Install the SDK wheel on runners and mirror pinned packages in the build index, including the reviewed model distribution when no local wheel was bundled. CPU Torch pins must be replaced with compatible CUDA builds and retested for GPU profiles. Provide Podman with NVIDIA CDI on GPU runners. Enable Git LFS, registry authentication and protected environments. Supply a clean checkout for every job and restrict deployment credentials to deploy jobs. Use isolated runners for untrusted changes with release-safe test data.
3. Run commission from the converted directory. For a submodule choose a destination inside the research checkout, supply a credential-free remote with --remote and publish the component commit before publishing the parent pointer. Review binary redistribution rights. No research notebooks, plots or training data belong in the service.
4. Supply independent read-only AXICON_INTEGRATION_SUITE and AXICON_PRODUCTION_SUITE directories on runners tagged axicon-integration and axicon-production. Freeze independently captured output, inputs and timings. Each suite.json entry has request, expected and ms. Store pixels under the requested revision. Tracking uses one `video.<extension>` recording and index instead of request. See the reference script. For a permitted accuracy drop supply labeled evaluation and an additional metric gate. Native certify always checks equivalence. Smoke only checks a loose timeout and correctness.
5. Each change builds two stage images and runs network-isolated comparisons. Inspect reports/<stage>/comparison.html and comparison.json, including the commit and weights hash. The HTTP path uses in-process requests with local pixels. Verify real source latency, broker delivery, quota, load and failover separately in integration. Share integrations/<stage>.json with authorized consumers. It includes contract, support, coordinates and queue information.
6. Protected manual deployment applies manifests after server validation and checks rollout health. The dashboard ships inside the component. Reapplying an unchanged Route requires no separate dashboard deployment. The job prints the HTTPS URL. If changing to internal, explicitly remove any earlier Route. The page shows a single pod. Use Prometheus and Grafana for aggregate history. Check AGENTS.md for diagnostics.

## Investigate a worker at /dashboard

The banner describes one instance. In a multi-replica deployment, use a sticky route or a direct pod connection for investigation. The trend restarts when the serving pod changes. Use Grafana for fleet history.

- **Healthy** means successful request P95 is within the configured target and the observed window contains no failures. The image window covers the most recent 60 seconds, capped at 256 predictions. P95 is nearest rank over successful predictions, including admission. It excludes network time, payload parsing and response delivery. Low traffic makes P95 noisy. Idle means no recent samples. No minimum traffic is assumed.
- **Degraded** means recent prediction failures or stale video streams. Choose **Inspect failures**, select a request, then look up its ID in upstream logs. A stage identifies where execution stopped. Queue and inference share a span because a batch can contain several requests.
- **Slow** means P95 exceeds the configured target. Click the P95 metric to see its target line. Inspect over-target requests ordered by duration. Stage means and the latency histogram are cumulative Prometheus measurements since startup. They have a different scope from the individual trace and recent P95. Inference is per batch.
- **Unavailable** means the worker readiness check failed. **Disconnected** means the browser could not refresh the data. Pause freezes the view for investigation. Trends cover the latest 60 browser samples. Clicking a metric changes the trend.
- Video uses the worst measured per-stream P95 against the video latency budget. Frame errors are cumulative. Select a stream for its counters and freshness.

The latest 256 prediction records are held in process memory until evicted or restarted. A request ID, transport, timestamp, status, duration and stage timings are visible to dashboard users. Use opaque IDs without personal data. Pixels, source paths, exception messages and prediction results are excluded. Requests rejected before the prediction handler are outside this view. Protect the dashboard route and its status API together.

## Monitoring multiple replicas

Use the generated Grafana dashboard for time ranges, traffic per pod and scrape availability. Select a namespace, then one or several pods. The default covers all replicas. Grafana needs a Prometheus source and an importer for ConfigMaps labeled grafana_dashboard=1. Verify that the ServiceMonitor is selected and scrapes include pod and namespace labels. Use the organization's log console and tracing system for older requests, subject to the data they retain. Per-request IDs are never Prometheus labels.

When upgrading from the experimental fleet dashboard, remove the optional history block from each catalog target before regenerating plans. Rebuild and roll out the worker. Verify the generated Deployment has no peer TLS mount, log-reader token or port 8443. The previous /dashboard/fleet and /dashboard/history routes and automatic peer comparisons are retired. After old pods drain, review stale resources in GitOps. Retire the dedicated peer Service, CA ConfigMap, serving certificate and dedicated log-reader grants only after checking ownership and other consumers. Applying a Deployment alone does not prune those resources. Do not remove shared logging infrastructure.

## Agent-assisted setup

In a research checkout run `axicon install-skill --claude` once. Ask Claude Code to run `/research-to-axicon` with the research directory and intended output. Let the agent inspect trusted inputs, prepare the profile and validate it against an independent baseline. Ask for a short list of unresolved choices such as resource ceiling and acceptable accuracy loss. Keep actual credential values in the platform secret store. Generated services load AGENTS.md through CLAUDE.md.

## Automatic NVIDIA AITune

In the sample organization catalog, choose **strict** for reference parity or **half** to allow up to 0.005 absolute loss on each labeled score. The latter also enables an FP16 TensorRT candidate. AITune compares TensorRT (TF32 disabled) and TorchInductor AOT for latency at batch 1 and the configured batch. Axicon separately measures the resulting service against the original.

### Platform setup

- Publish the 0.7.0 wheel internally and install it on compare runners. Regenerate and review existing component pipelines. This runs in generated GitLab compare jobs, independently for integration and production.
- Assign both stage and device tags, for example axicon-integration and axicon-L4. Use a dedicated Podman runner with NVIDIA CDI, matching deployment GPU and driver, CUDA Torch >=2.8, build tools for Inductor and ample disk and writable /tmp. Allow the build to resolve aitune==0.8.0 and its CUDA dependencies from a trusted mirror. Existing packages are constrained during installation. Replay and tuning containers run offline. Treat model archives as trusted executable artifacts.
- Keep the frozen evaluation suite at AXICON_INTEGRATION_SUITE or AXICON_PRODUCTION_SUITE. Mount a separate directory in the same format at its tuning/ child or set AXICON_INTEGRATION_TUNING or AXICON_PRODUCTION_TUNING. Include suite.json, local rasters or one `video.<extension>` recording. The tuner only mounts calibration inputs. Exclude related scenes manually during splitting. Checks reject identical manifests, shared image IDs and identical video bytes but cannot identify a re-encoded clip. Capture keeps up to 16 samples after warmup.
- For labeled comparison add label to every evaluation case. Native detection expects boxes (xyxy) and labels. Otherwise provide adapter.evaluate or quality_metric pointing to an included module:function taking (predictions, labels) and returning named normalized higher-is-better scores. Predictions use the expected output keys. Without complete labels or a scorer the candidate must match the reference under the usual parity check.

### Selection and recovery

The original must reproduce research. CI saves the tuned archive and manifest in a candidate image. Startup checks the target and checksum. Three alternating runs per image must use the same evaluation suite. Each candidate run must meet quality, throughput and p95 requirements. Promotion requires at least 3% higher median throughput. Video timing excludes decode. This is an engineering threshold, not a statistical guarantee.

Check reports/<stage>/aitune.json for step, selected and fallback. On missing calibration, build errors, failed checks or insufficient gain, CI validates the original against the stage SLA again. A failing original blocks release. Protected pushes and manual deployment remain unchanged. Roll back the image for a startup mismatch.

Automatic tuning targets L4, A100 and H100 for single-model Torch inference with positional batched tensors, including compatible vision modules, prompt image encoders and predict wrappers. Unsupported boundaries fall back. CPU, V100, other GPUs, classical models, ONNX, Triton and dual-model video retain their standard path. A CPU save/load smoke test exercises Torch Eager only.
