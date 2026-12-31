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
4. Supply independent read-only AXICON_INTEGRATION_SUITE and AXICON_PRODUCTION_SUITE directories on runners tagged axicon-integration and axicon-production. Freeze independently captured output, inputs and timings. Each suite.json entry has request, expected and ms. Store pixels under the requested revision. Tracking uses video.mp4 and index instead of request. See the reference script. For a permitted accuracy drop supply labeled evaluation and an additional metric gate. Native certify always checks equivalence. Smoke only checks a loose timeout and correctness.
5. Each change builds two stage images and runs network-isolated comparisons. Inspect reports/<stage>/comparison.html and comparison.json, including the commit and weights hash. The HTTP path uses in-process requests with local pixels. Verify real source latency, broker delivery, quota, load and failover separately in integration. Share integrations/<stage>.json with authorized consumers. It includes contract, support, coordinates and queue information.
6. Protected manual deployment applies manifests after server validation and checks rollout health. The dashboard ships inside the component. Reapplying an unchanged Route requires no separate dashboard deployment. The job prints the HTTPS URL. If changing to internal, explicitly remove any earlier Route. The page shows a single pod. Use Prometheus and Grafana for aggregate history. Check AGENTS.md for diagnostics.

## Fleet live at /dashboard

Organization manifests enable Fleet live for multiple replicas or any target with history. Rebuild the worker image and apply the rendered resources together. Keep one worker process per pod. The browser refreshes every two seconds. Select a warning to isolate a pod. Select a request to pause, then open its ID in History. The tabs carry the pod, outcome and ID in the URL fragment. Select a bar for a one-second log interval. Log timestamps can differ from event times. Widen the range or refresh after ingestion if the ID is missing. Returning to live only finds IDs still in the sample.

Counts cover 30 complete seconds including idle time. Successful P95 uses up to 512 durations per second per replica. The fleet shows the worst pod P95. Up to 256 recent event traces per replica are available. For video the events include processed frames and terminal stream failures. The separate instance view contains stream-level counters.

Each ready pod with at least 20 events needs two equally eligible peers of its own version. Error alerts require three failures, at least twice the peer median rate and five percentage points above it. Latency needs 20 successes on each participant. P95 must reach twice the peer median and exceed it by at least 20 ms and four median absolute deviations. A skewed workload can trigger an alert. Compare source mix before treating this as a pod defect. A shared slowdown can exceed the absolute budget without a peer outlier. Alerts expire with the window and do not restart workers.

Allow DNS and TCP 8443 between component pods. The headless Service includes unready endpoints. OpenShift provides a serving certificate and injected CA bundle. Peer snapshots require dashboard credentials over TLS. Only the internal listener serves /snapshot. Keep dashboard credentials consistent across replicas. Roll workers after certificate rotation. No Kubernetes API reader role is needed for live. Missing coverage compares responding names with discovered IP count and configured replica count. Use single-stack DNS and update the configured count when changing scale. On complete failure the last view is marked disconnected. Check DNS, mounted certificates, credentials and connectivity. See the [fault drill](../benchmarks/live/README.md).

## Investigate one worker at /dashboard/instance

Instance details describe the worker serving the route. Use a sticky route or direct pod connection for a specific worker. The trend restarts when the serving pod changes.

- **Healthy** means successful request P95 is within the configured target and the observed window contains no failures. The image window covers the most recent 60 seconds, capped at 256 predictions. P95 is nearest rank over successful predictions, including admission. It excludes network time, payload parsing and response delivery. Low traffic makes P95 noisy. Idle means no recent samples. No minimum traffic is assumed.
- **Degraded** means recent prediction failures or stale video streams. Choose **Inspect failures**, select a request, then look up its ID in upstream logs. A stage identifies where execution stopped. Queue and inference share a span because a batch can contain several requests.
- **Slow** means P95 exceeds the configured target. Click the P95 metric to see its target line. Inspect over-target requests ordered by duration. Stage means and the latency histogram are cumulative Prometheus measurements since startup. They have a different scope from the individual trace and recent P95. Inference is per batch.
- **Unavailable** means the worker readiness check failed. **Disconnected** means the browser could not refresh the data. Pause freezes the view for investigation. Trends cover the latest 60 browser samples. Clicking a metric changes the trend.
- Video uses the worst measured per-stream P95 against the video latency budget. Frame errors are cumulative. Select a stream for its counters and freshness.

The latest 256 prediction records are held in process memory until evicted or restarted. A request ID, transport, timestamp, status, duration and stage timings are visible to dashboard users. Use opaque IDs without personal data. Pixels, source paths, exception messages and prediction results are excluded. Requests rejected before the prediction handler are outside this view. Protect the dashboard route and its status API together.

## Fleet history on OpenShift

Use **History** in the authenticated service dashboard. Select the interval (up to seven days per query), compare pod activity, click a time bucket to zoom, select a pod and filter by outcome or exact ID. The selected record shows its version, transport, log time and per-request stages. Selecting the pod name in the detail view locates the same ID in that pod. Refresh explicitly to move a relative window. Live pod shows current readiness. History includes terminated pods and cannot identify quiet or unready replicas that produced no events.

### One-time target enrollment

History is opt-in. Add the following mapping to the approved target under each applicable stage in the organizational catalog. Replace the sample names with those provisioned by the cluster administrator.

~~~yaml
history:
  gateway: https://logging-loki-gateway-http.openshift-logging.svc:8080/api/logs/v1/application
  reader: axicon-log-reader
  caConfigMap: axicon-service-ca
~~~

- Use an OpenShift Logging application tenant which already collects the worker's stdout and preserves its message. This integration expects Loki stream labels log_type=application, kubernetes_namespace_name, kubernetes_pod_name and kubernetes_container_name=worker. Verify the labels first, especially with OTLP pipelines. The API appends /loki/api/v1/query_range to the configured gateway.
- Provision a dedicated service account allowed to read the application logs of this namespace through the gateway. Check access with your platform administrator. A projected token is readable by the entire worker, including the model. Use a dedicated namespace and trusted model code. The manifests do not create role bindings or grant cluster-wide access.
- Supply the OpenShift service CA bundle under service-ca.crt in a dedicated ConfigMap, for example one annotated with service.beta.openshift.io/inject-cabundle=true. Allow HTTPS egress to the gateway. The deployment requests a rotating one-hour token and reads it server-side on each query. Keep the existing dashboard Secret and TLS Route. There is no additional public endpoint outside /dashboard.
- Rebuild the SDK wheel from this revision in the internal index and rebuild the worker image. Render and apply the stage manifests through the normal pipeline. Check one known ID in Fleet history and compare the result to the request log. Verify a denied reader returns an error rather than an empty success. Missing mounts can prevent startup. Omit history to retain live-only operation.

### Scope, cost and limits

The worker writes one AXICON_EVT1 line per completed prediction attempt including failures handled by Runtime.predict. It captures the transport, opaque request ID, model version, processing time, stage durations and status. Video emits one event per inferred frame (stream/epoch/index) plus terminal reconnect failures. Frame time is post-decode latency. It does not include per-frame stage spans, dropped frames or sink acknowledgements. Never use sensitive identifiers. Hex and base64 are encodings, not confidentiality controls. Do not promote IDs to Loki labels. Enabling this increases log volume and synchronous stdout work, particularly for high-rate video. Size forwarding and retention accordingly.

Historical counts are computed by Loki across the selected range, independently of pagination. Times refer to the log timestamp. Loki retention, ingestion delay, forwarding losses and duplicate ingestion affect these counts. The list fetches 100 entries per page, preserves timestamp ties and asks for narrower filters if more than 100 events have the same nanosecond timestamp. Use exact ID search to trace retries. History starts with the first instrumented event. Existing ServiceMonitor and Grafana resources continue to serve long-term metrics.

See [the three-replica test](../benchmarks/history/README.md).
