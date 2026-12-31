# Ship this model • a real notebook to a running API

The [release profile](ship.yaml) selects the box-prompt experiment in Meta's [original SAM predictor notebook](https://github.com/facebookresearch/segment-anything/blob/main/notebooks/predictor_example.ipynb). It uses the original truck image. The notebook specifies ViT-H on CUDA. This example explicitly substitutes ViT-B, its checkpoint and CPU for both paths. The original notebook remains untouched.

## Start without YAML

Run `axicon studio --root "$WORK"` in a trusted environment with Studio, the research package and its dependencies installed. Use one checkout per subfolder. In **Ship**, enter the checkout folder relative to the workspace. Leave CPU selected or choose CUDA. Click **Scan folder**.

| Research checkout | Inputs inside it | Choice when ambiguous |
|---|---|---|
| Original SAM | Predictor notebook, referenced image and a local checkpoint such as sam_vit_b_01ec64.pth | Box or box plus points, and checkpoint |
| RF-DETR detection | Package exposing from_checkpoint, local detector weights and a JPEG, PNG or WebP in the root, images/ or samples/ | Sample and checkpoint |

**Create profile** writes ship.yaml inside that checkout, exclusively. Existing profiles are reusable from the dropdown. Review the selected cells, image, device and checkpoint substitutions before **Ship this model**. Scanning parses Python without running it. Shipping executes trusted code including entire setup cells and package builds. Use disposable checkouts. Keep generated files and weights private.

The SAM scanner follows variable assignments and set_image backwards from a single-mask prediction. Dynamic control flow, hidden state and arbitrary notebook commands require manual review. Detection uses a 0.5 confidence threshold and rejects empty baselines. A successful preview compares one example through the local API. It does not establish accuracy or capacity. For other protocols supply a reviewed frozen suite. Organizational bindings are optional for local use. To generate CI and deployment artifacts use approved catalog and answers paths as below.

## Preconfigured example with organizational bindings

Use a dedicated trusted workspace, Python 3.12, Git LFS and a configured Git identity. Install compatible PyTorch and torchvision wheels. From the Axicon checkout install `python -m pip install -e '.[studio,video]' matplotlib`. Place the reviewed SAM checkout at $WORK/research and the authorized ViT-B checkpoint at $WORK/sam_vit_b_01ec64.pth. The checkout must include notebooks/images/truck.jpg. Use a disposable working copy because package builds can write build metadata.

~~~sh
python -m pip install --no-deps "$WORK/research"
cp examples/ship/ship.yaml "$WORK/"
cp examples/organization/{catalog,answers}.yaml "$WORK/"
axicon studio --root "$WORK"
~~~

The sample catalog contains placeholder bindings. For real environments use the [organizational catalog](../../docs/operations.md) and existing Secret references. Never commit the workspace, checkpoint, copied fixtures or a generated shipments directory to the SDK.

## One click for the researcher

Open the **Ship** tab. A single profile is selected automatically. Check **Review the run plan** for the exact code, input and overrides. Choose **Ship this model** once. The profile is a trust boundary. Selected cells run Python with your local permissions and package builds can execute arbitrary code. Use an isolated environment without production credentials. Do not expose Studio on a shared network.

1. Capture a reference by running cells 10, 13, 17, 19 and 40 in order, then evaluating the actual prediction from cell 41. Count Markdown cells starting at zero. Review the indices when the upstream notebook changes.
2. Preserve the RGB pixels passed to set_image as lossless PNG and capture the XYXY prompt, mask and score. The preview expects pixels at this boundary. Upstream image transformations are not silently copied into the service.
3. Generate the service, build its inference package and install the bundled model wheel into a private run directory. Other dependencies come from the active environment.
4. Start a loopback FastAPI process on an available port. Verify readiness, dashboard, metrics and OpenAPI. POST the fixture and compare the COCO RLE mask exactly and the score with numeric tolerance. Enforce the stricter configured rate and p95 limits.
5. With catalog and answers configured, create a local Git repository with Git LFS, CI, contracts, container recipe and OpenShift deployment scripts. Verify **Service live**, the mask overlay, **Dashboard** and **API**. Choose **Stop preview** to release memory.

The run is under `shipments/<name>-<unique id>/`. Read status.json, provenance.json, request.json, reports/local/comparison.html and operational/AGENTS.md. build.log may contain private project diagnostics. If a candidate fails, the previous preview stays up. Only one successful preview is kept running. Replacing a preview temporarily requires room for two models. The generated repository uses protected CI for remote release. No image push, external messaging or oc apply takes place in Studio.

## Other models

A profile at the workspace root or one level below is discovered automatically. Paths resolve relative to the profile and must stay inside the workspace. Select a reviewed profile by relative path for deeper folders. Use either reference_cells with a single-mask predictor notebook or suite pointing at a frozen independent suite.json directory. For existing suites omit replacement literals. For example:

~~~yaml
name: boxes
task: detection
source: rf-detr
weights: rf-detr-nano.pth
suite: golden/detection
catalog: catalog.yaml
answers: answers.yaml
p95: 1200
min_rate: 0.5
~~~

The package must be installed and support the [conversion protocol](../../benchmarks/tasks/README.md). Image size is inferred from the fixture unless size is supplied. For a classifier use a source such as train.py:Net with inferable normalization. For dense flow use a reviewed model package or the separate Vision tasks converter. For tracking provide size and an ordered clip suite. Tracking runs offline video certification instead of an image POST endpoint. Without catalog and answers Studio creates the tested package and replay report only.

## Repeat the browser check

Install Playwright and Chromium in the test environment. With Studio running on its default port and only this one profile available, run `AXICON_WORKSPACE="$WORK" python examples/ship/browser.py`. Optionally set CHROMIUM to an installed executable. The test opens Studio, clicks Ship, checks the release and contracts, sends another prediction, checks the dashboard and stops the process. A single truck example is a regression check. It cannot establish accuracy, capacity or tail latency in production.
