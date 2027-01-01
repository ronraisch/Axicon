# The notebook passed. What happens after ship?

Start in a trusted service directory. Run `axicon ops --help`. The tools use local files, existing service APIs and the existing CI jobs. No extra database or cluster controller is required.

## Reproduce an incident

1. Export the existing protected dashboard status to recent.json. Run `axicon ops incident recent.json`. The first stage by accumulated time is a place to investigate. Inspect individual request spans because one expensive outlier can skew the ranking.
2. Match the failing ID to a retained request from the caller, Studio shipment or the gateway's bounded /failures buffer. A trace alone does not contain the original payload. Save just that request to request.json. Pin the version and check that the source revision is still available.
3. Run the following with the corresponding read-only fixture directory. In a Studio shipment the request and fixtures are next to service/. The sandbox starts the actual application without RabbitMQ. Open http://127.0.0.1:8081/docs for interactive requests. FastAPI's default Swagger assets may require network access. The JSON endpoint works offline.

~~~sh
axicon ops doctor
axicon ops replay ../request.json --fixtures ../fixtures
axicon ops sandbox --fixtures ../fixtures
~~~

Doctor checks configuration, module presence and weight paths. A successful check still requires an inference smoke test. Both commands execute trusted model code. A remote inference engine can still contact its configured server. Without --fixtures the configured pixel sources are used.

## Compare the release

~~~sh
AXICON_REVIEW_PIXELS=1 axicon certify ../fixtures --stage integration --output reports
axicon ops plan video-release/trials.json --target 60 --p95 120 --floor 0.85
~~~

With Pillow installed, open reports/integration/comparison.html locally. Move the slider across reference and service overlays. The difference image compares rendered boxes and COCO masks, up to six local raster requests and 100 objects per type. The numeric gate still compares the original outputs. Only enable this for media that may be embedded in the report. Keep these reports out of Git.

Studio → Plan uses the same capacity estimate, including 20% headroom. Adjust the minimum score to see passing trials. Nested video scores use the minimum across streams and metrics. At zero, unscored trials can appear in the table only. A minimum score differs from an allowed drop. Check the original task metrics and validate on holdout.

For commissioned GitLab jobs set AXICON_BASELINES to an immutable runner directory containing integration/comparison.json and production/comparison.json from a trusted release. AXICON_MAX_REGRESSION defaults to 0.10. A higher P95 or lower rate beyond this fraction blocks publishing. The comparison checks the component, task, stage, suite checksum and measurement scope. Use the same hardware and load. Without a baseline the existing parity and SLA gates apply. Keep calibration files separate. The authoritative result is comparison.json.

For video, set video.policy to adaptive_motion to combine source timestamps, minimum sampling rate, motion and queue pressure. Test both quiet periods and short events. With decoder auto, optimize-video explores CPU on CPU workers and CPU plus NVDEC on CUDA workers. Only successful trials are eligible. Supply decoders explicitly to constrain the search. The trial budget may limit coverage.

## Connect a team

~~~sh
axicon ops choices catalog.yaml
axicon ops deploy catalog.yaml answers.yaml
axicon ops catalog ../services
axicon ops diff old.yaml axicon.yaml
axicon ops contract integrations/production.json --old previous.json
~~~

The deploy command previews both plans. It never applies a manifest. Reuse named endpoints through Studio or the catalog. Diff prints changed paths only. Catalog reads checked-out integrations folders, so it describes declared bindings rather than live cluster state. Commission creates test_contract.py and updates integration JSON in render.py. Tests validate request examples and schemas. Rendering checks the committed contract for interface changes before refreshing the published artifact. For a deliberate change, review the new contract with consumers and update the committed snapshot. Use the generated protected manual jobs to deploy.

## Change models without unloading a live worker

Start both services and check readiness. Use a trusted, atomically replaced routes.json file.

~~~json
{
  "satellite": {"url":"http://127.0.0.1:8101","version":"4"},
  "airborne": {"url":"http://127.0.0.1:8102","version":"7"}
}
~~~

Run `axicon ops route routes.json`. POST to /v1/predict with source matching a configured upstream source and model_version set to active or the pinned version. A changed table is checked at most once per second on traffic. On a failed readiness check /ready shows stale and the previous routes stay active. This switches warm services and costs memory for both. It never replaces weights inside a running model. Local routing is optional.

For two versions serving the same source, run the existing gateway separately.

~~~sh
axicon gateway http://127.0.0.1:8101 http://127.0.0.1:8103 --candidate-version 5 --shadow 10 --percent 0
~~~

Start with shadow traffic. Review /status, then restart with a small --percent for canary and an explicit --max-disagreement. The gateway calls stable on every request, compares the candidate sample and returns stable on rollback. Use isolated inference targets without downstream side effects. The in-memory window resets on restart. Protect all local endpoints, especially /failures and /observations.

Save two comparable /observations windows as JSON. Run `axicon ops drift before.json after.json` with the studio extra. A two-sample SciPy KS check flags a change in object count or confidence with at least 30 values per window, distance at least 0.2 and p below 0.005. This is a screening signal, especially for discrete counts and correlated frames. Confirm with labels. Run `axicon ops learn after.json --limit 30` or open /review to collect IDs for labeling. Disagreements, label mismatches and confidence near 0.5 receive priority with rotation across source and class groups. Link IDs to original inputs in the authorized annotation system. No automatic training or pixel retention occurs.

## Agent workflow

Run `axicon install-skill --claude` once in a new project. In existing projects review local modifications before updating. Ask axicon-review for an independent audit, axicon-incident for failure triage and axicon-optimize for a recommendation. They are read-only Claude Code instructions. Run `axicon ops cleanup SERVICE/manifest.json` in research to list omitted scripts and notebooks. Inspect dynamic dependencies and renamed files manually. Nothing is deleted.

Install the agents extra for MCP. Configure a local stdio client to launch `axicon ops mcp` in a trusted evidence directory. Tools read axicon.yaml, catalog.yaml, recent.json, trials.json and reports/<stage>/comparison.json. Only place sanitized inputs there. No shell, upload or deployment tool is provided.

## CPU verification

The release exercise used the original facebookresearch/segment-anything notebook (predictor_example, cell 41, ViT-B) and pytorch/vision v0.23.0 with matching TorchVision operators. The environment had SAM installed from the checkout and the released weights staged locally. FudanPed00054.png was copied to the root for discovery. The other inputs were the notebook truck and the repository's basketball.mp4. The scan produced each ship.yaml from a listed choice. No model-specific adapter was added for this exercise.

| Path | Frozen cases matched | Boundary |
| --- | ---: | --- |
| SAM prompt segmentation | 1 mask case | FastAPI loopback |
| SSDLite detection | 1 image with 3 detections | FastAPI loopback and separate CLI replay |
| RAFT Small optical flow | 2 adjacent frame pairs | FastAPI loopback |
| SSDLite with ByteTrack | 12 frames | Offline video worker |

These small samples exercise conversion and output parity. They do not establish labeled accuracy, capacity or hardware acceleration. The SSDLite standalone repository also passed generated contract tests and rendered both OpenShift environments with the example catalog. No live cluster was involved.
