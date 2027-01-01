# Axicon field guide

Run `axicon guide TOPIC` from any folder. No model, project or credentials are needed. Start with the smallest relevant section. Get exact local fields with `axicon guide --schema request` or `axicon guide --schema config`. Run `axicon COMMAND --help` for installed flags.

| Topic | Use it when |
|---|---|
| start | You have never used this SDK |
| migrate | You received research code or a notebook |
| model | You need custom preprocessing, inference or decoding |
| pixels | Inputs come from storage or a crop API |
| video | Order, buffering or track identity matters |
| verify | You must prove parity or improve speed |
| release | You need a repo, contracts, CI or OpenShift |
| debug | A prediction or rollout failed |

## start

Python 3.12+. Install from a trusted SDK checkout with `python -m pip install -e .`. The distribution is `axicon-serving`. Run `axicon init demo` with a fresh destination. Run these commands **inside demo**.

~~~sh
axicon validate
axicon benchmark -n 8
axicon serve
~~~

Expect warmup, then a JSON sample with `status=ok`, `frame=tile_pixels` and mean near 32827.51 on the seeded raster. The server stays running. In another terminal inside demo run `curl -fsS localhost:8080/v1/predict -H 'Content-Type: application/json' --data-binary @request.json`. Check `/ready` and `/dashboard` locally. Stop the server when finished.

The project is the working directory containing axicon.yaml and algorithm.py. `axicon --config other.yaml validate` changes the file read, not the base directory for imports, data and weights. Review code before running it. Validation loads the model.

## migrate

Install the studio extra in an isolated research environment. Run `axicon inspect PATH`. It reads sources statically. Review skipped cells and imported helpers. Conversion may import project code, build packages or load checkpoints. Confirm provenance first. Preserve the source tree and capture independent research outputs before refactoring.

| Evidence | Choose one route |
|---|---|
| Self-contained Torch classifier with zero-argument constructor | `axicon convert train.py:Net weights.pt service --size 28 28 --mean 0.13 --std 0.31`, substituting actual normalization |
| Registry predictor with set_image and one explicit single-mask call | `axicon convert study.ipynb sam_vit_b_01ec64.pth service --task segmentation --size 256 384 --cell 6` |
| Installed package with from_checkpoint and compatible predict output | `axicon convert ./reviewed-repo weights.pth service --task detection --size 512 512` or use `--task tracking` for video |
| Torchvision optical flow | `axicon convert torchvision.models.optical_flow:raft_small flow.pth service --task dense --size 216 384` |
| Custom math, unsupported protocol or necessary helper logic | `axicon init service` then follow `axicon guide model` |

Use a fresh destination. Sizes are height then width. Native routes use RGB uint8 and require the reviewed model packages installed. Notebook indices include markdown and start at zero. A selected cell identifies the protocol. The converter does not copy arbitrary transforms. Verify resize vs crop, color, padding, class order, threshold, output coordinates and state. Ask only about unresolved choices. When reference evidence is missing report parity as unverified.

## model

For a vision chat service, install the vlm extra and run `axicon init service --backend vllm` or use openai. Set AXICON_VLM_URL to an approved /v1 base and supply AXICON_VLM_KEY outside Git. Set vision.endpoint to the served model name locally, or its catalog alias for commission. Metadata can include question or pair. See docs/vision.md for task outputs, video, detector verification and tuning.

In a new `axicon init demo` project replace algorithm.py with the following. Keep `entrypoint: algorithm:Model` in axicon.yaml.

~~~python
from axicon import VisionModel


class Model(VisionModel):
    def predict_batch(self, x):
        return {"mean": x.mean(axis=(1, 2, 3))}
~~~

For raster inputs `preprocess(self, tile)` gets pixels [C,H,W] and boolean valid [H,W]. Default casts to float32 and does not normalize. The example assumes every pixel counts. Mask NoData explicitly if required. The worker stacks N items. Return a mapping of finite arrays with leading dimension N, including when N is one. `postprocess(self, outputs, tile)` gets one item without N and returns a JSON dict. Keep request state local. Decode variable-length detections here. Preserve tile coordinates.

For Torch use `axicon init demo --backend torch` or `--backend cuda` with the torch extra and matching wheels. Implement `load_model(self, weights)` returning a torch module with dict outputs. Keep weights relative to the project and use strict state loading. Check `axicon matrix`, then validate on the target. CPU ONNX and remote Triton have different contracts. Triton requires batch 1 in Axicon.

## pixels

Use `axicon guide --schema request` for exact input. The caller sends metadata through POST /v1/predict or the configured Rabbit queue. Require an existing source alias, matching model_version and window size. A prompt uses local point or box coordinates. Dense flow takes a second ImageRef in pair. The revision identifies immutable source data.

- A local directory, NFS or S3 maps to ROOT/revision/image_id. Keep the extension. No path separators. Bands are one-based. Out-of-bounds padding is invalid.
- For HTTP use a trusted endpoint in sources. The crop response must include X-Revision, contiguous little-endian CHW pixels, optionally X-Mask u8 and a validity plane. `AXICON_TOKEN_PIXELS` is for alias pixels.
- Configure `fetch.pixels.split_at_pixels` as the first area to split, and `max_concurrency` per source per process. Never independently normalize each fragment. A split changes transport only.
- On a test endpoint run `axicon validate --request request.json --strict-fetch --report fetch.json`. A reactive split can succeed at runtime and still fail preflight. Review suggested limits and retest.
- For a different protocol register an installed connector in `axicon.pixels.v1` and reference `plugin:NAME` in the SDK config. The organizational catalog has a narrower URI allowlist.

## video

Install the video extra or tracking for trackers. Run `axicon init camera --video`. Inside camera set `export CAMERA_1=/absolute/path/to/clip.mp4` and run `axicon validate` then `axicon video --output results.jsonl`. Start with an offline recording. Review timestamps, decoded and inferred counts, gaps and end-of-stream behavior before live operation. The server consumes configured streams. It has no raster POST endpoint.

Variable FPS works automatically. Provide timestamp in seconds per frame. Use frame.delta for elapsed time between delivered inputs, source_delta for the original interval and source_fps in the output for the rolling input rate. video.fps sets the sampling target. Never assume it is the camera rate. Check out_of_order, timestamp_gap and estimated_timestamp counts.

Use `frame.rgb()` in custom preprocessing. Use StatefulVideoModel.create_state and consume for per-camera history. Check identity isolation across cameras and reconnects. Keep clock, stride, crop mapping and tracker reset semantics. `axicon optimize-video --search search.yaml` explores recording configurations. Repeat on separate holdout clips. Track drop rate, per-stream latency and labeled task quality independently.

## verify

Pick the evidence format that matches the route. Keep each baseline immutable and independent of candidate code.

- Local smoke test: `axicon validate` warms up. `axicon benchmark -n 64` exercises a repeated local request and scheduling without network or broker. Report target hardware, input size, batch, rate and p95.
- Tensor models: `axicon optimize tune.npz holdout.npz` uses scene-disjoint NCHW pixels, optional NHW boolean valid and labels. Default equality is strict. For supervised scores implement evaluate(predictions, labels) with normalized higher-is-better values. Review release/trials.json and holdout.json.
- Converted classifiers: `axicon release tune.npz holdout.npz` also expects original normalized inputs and scores in holdout. Preserve class order.
- Native tasks: `axicon certify /absolute/suite --stage integration --min-rate 5 --p95 250` uses example budgets. Use actual agreed limits. The directory contains suite.json entries with request, expected and ms plus local revision directories. Tracking uses index and one `video.<extension>` recording. Compare boxes, labels, masks, identities or flow as appropriate. Exact fields and numeric tolerances cannot establish labeled accuracy.
- Video tuning: see `axicon guide video`. Never choose parameters on the final holdout.

If equivalence fails compare decoded pixels, transformed tensors, raw predictions and output decoding in that order. Do not overwrite gold or relax the gate to pass.

## release

Generated GPU compare jobs run AITune on eligible Torch components. Choose the catalog quality budget. Keep independent calibration media in tuning/ beside suite.json. Inspect reports/<stage>/aitune.json for selection or fallback. For an isolated save test install axicon-serving[aitune] and run axicon aitune PATH --output /tmp/tuned from the component directory. CPU uses Torch Eager for plumbing checks only.

Read the existing organizational catalog. Resolve team, target, source, broker, budget, objective, quality, layout and dashboard. Use IDs or unique labels. Ask for missing bindings by logical name. Keep secret values out of prompts, code and reports.

From the converted project run `axicon commission --catalog /path/catalog.yaml --answers /path/answers.yaml --destination ../service-ops`. This creates a local Git repository and commit using Git LFS. A submodule needs --remote and a destination in the parent checkout. Review the allowlist, dependencies, component/axicon.yaml, AGENTS.md and both integrations/*.json contracts. Check that the service can run without the research tree.

Provision isolated GitLab runners, per-stage read-only fixture mounts, package mirrors, registry, OpenShift Secrets, quotas, PVCs and broker queues. Review reports/integration and reports/production separately. The stage name alone does not prove a deployment. After authorized rollout verify /ready, an approved end-to-end case, the TLS dashboard and rollback revision. Report the commit, tested scope, metrics and any missing live checks.

## debug

Identify component, commit, stage, pod, model version and one redacted request ID. Check /live, /ready and /dashboard. Compare with a known-good request in integration.

| Signal | First discriminating check |
|---|---|
| Startup fails | Run validate in the service directory. Check imports, weights, CPU/CUDA build and memory. |
| 422 | Compare request schema, source alias, version, H/W, pair and prompt bounds. |
| 429 | Check inflight requests, capacity and downstream latency before raising concurrency. |
| 502 or 504 | Check source path, credentials by reference, revision, crop response, retries and deadline. |
| 503 | Check model logs and broker readiness. Isolate compute with local fixtures. |
| Duplicates | Correlate request_id and model_version with broker redelivery. Confirm consumer deduplication. |
| Slow video | Compare received, inferred, skipped and expired frames per stream. Inspect buffer and decode time. |
| Dashboard 401 | Check the dashboard Secret binding when AXICON_STAGE is set. Never print its values. |

Keep production unchanged during diagnosis. Report the failing stage, smallest reproduction, evidence and next safe action.

Run `axicon ops doctor` in a trusted service. For a Studio shipment run `axicon ops replay ../request.json --fixtures ../fixtures`. For interactive testing run `axicon ops sandbox --fixtures ../fixtures` and open /docs on localhost port 8081. Both run the configured engine with RabbitMQ disabled. Use `axicon ops incident recent.json` for a dashboard export. On a trusted local machine AXICON_REVIEW_PIXELS=1 enables rendered detection and mask comparisons in certify reports. These reports embed pixels.

Use `axicon ops --help` for catalog, route, contract, drift, learn and plan. The ops deploy command is a preview of the two contracts. Set AXICON_BASELINES to an approved reports directory in CI to enforce stage-specific performance gates. The agents extra enables the optional read-only stdio server via `axicon ops mcp`.
