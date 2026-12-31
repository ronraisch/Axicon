---
name: research-to-axicon
description: Extract a minimal reproducible Axicon inference service from research scripts, training repos and notebooks. Use for model handoff, serving, optimization and OpenShift packaging.
---

# Research to Axicon

Work in the research repository. Preserve the research tree and uncommitted changes. Build an isolated inference/ subtree and run Axicon from there. Keep the source paths, selected checkpoint hash, preprocessing constants, decision record and reproducible commands in inference/HANDOFF.md.

## Reconstruct the baseline before refactoring

1. Inspect repository guidance, tracked files, lock files, eval and predict commands, experiment configs and notebook cells. Trace the last validated evaluation from raw pixels to public results. Identify EMA vs raw weights, architecture flags, label order, thresholding, resize/letterbox transform, pixel range, dtype, band order, valid masks, coordinate frame, NMS and inverse transform. Resolve conflicts from saved evaluation artifacts. Never infer normalization from bit depth alone.
2. Identify direct dependencies and dynamically registered models. Inspect before importing scripts that train, download, mutate data or load pickled objects. Use trusted local weights, strict state loading and evaluation mode. Do not silently remove TTA or any inference-time computation.
3. Run the original predictor in isolation. Freeze outputs for representative cases including empty, edge, rotated, small and dense objects. Save approved fixtures outside git. Record hashes. If the reference cannot run, name the missing artifact and mark parity unverified.
4. Ask one short grouped question only for unresolved consequential choices. Typical choices are target CPU/GPU and memory, latency vs throughput, largest acceptable absolute quality loss overall and on small objects. Reuse existing environment bindings and evaluation policy. Ask which checkpoint only if evidence is ambiguous. Keep zero loss by default. Never choose a metric threshold to make a failing test pass.

## Extract and verify

- Move only the reachable inference path into small modules for model construction, transforms and decoding. Preserve licenses. Remove training-only dependencies, optimizer setup, logging services, notebooks, absolute paths, CLI side effects and unnecessary filesystem writes. Test imports without the research tree on PYTHONPATH. Keep a minimal dependency lock per target.
- Inspect installed axicon.Config.model_json_schema() and axicon.Request.model_json_schema(). Create axicon.yaml and algorithm.py with an axicon.VisionModel subclass. Implement preprocess(tile) returning one NumPy tensor, postprocess(outputs,tile) returning a JSON dictionary. Use load_model(weights) for torch with dict output and leading batch axis, or predict_batch(x) for NumPy. Use identity-safe preprocessing for NoData. For geometric metadata use deterministic reconstruction from tile, never mutable request state on the model.
- Compare original and extracted raw tensors and final results at batch 1, partial and full size, shuffled and concurrent. For OBB match class and oriented IoU one-to-one. Test threshold boundaries and report recall by size. Preserve exact frame conventions. Fail on ordering leaks, nonfinite values and missing evaluation strata.
- Create independent tune.npz and holdout.npz grouped by scene with pixels[N,C,H,W], optional boolean valid[N,H,W] and numeric labels without pickle. Implement evaluate(predictions, labels) returning nonempty normalized higher-is-better metrics including small-object recall where relevant. Run axicon validate, then axicon optimize tune.npz holdout.npz. Review release/trials.json and holdout.json. Keep the holdout sealed until selection. Reject regressions. Measure actual HTTP/AMQP throughput on target hardware separately.
- Package only the inference allowlist, selected weights and config. Preserve relative artifact paths. Render axicon --config release/axicon.yaml deploy --image IMAGE --secret SECRET. Check probes, resources, PVC, dashboard selector and monitoring CRDs. Run oc apply --dry-run=server when authorized. Deploy only on request.
- Deliver runnable commands, changed files, metrics with units and target hardware, outstanding access gaps, rollback image and limitations. Never report a rendered manifest as a deployed workload.

## Pixel API acceptance
For each HTTP source supply a representative full model window, using immutable metadata and the exact channel order. Run axicon validate with repeated --request sample.json arguments, --report fetch.json and --strict-fetch. If the response indicates an explicit size failure, set fetch.<source>.split_at_pixels conservatively and verify again. Investigate ambiguous failures before adopting a threshold. Never shrink the inference input, change the original offset or perform inference per fragment. Keep the full-model parity gate.
