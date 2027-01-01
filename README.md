[![Axicon — From notebook to service. Play the launch film](docs/assets/launch.svg)](https://raw.githubusercontent.com/ronraisch/Axicon/main/docs/assets/Axicon-Launch-Cut.mp4)

[**Watch the film · 48.5s**](https://raw.githubusercontent.com/ronraisch/Axicon/main/docs/assets/Axicon-Launch-Cut.mp4) · [Try it on CPU](#run-your-first-tile) · [Open Studio](docs/studio.md) · [Agent quickstart](AGENTS.md) · [עברית](examples/notebook/README.md)

# The notebook works. Can we ship it?

Your best model is in `final_FINAL_ok.ipynb`. The checkpoint lives on a shared drive. The demo works as long as you remember to run cell 9 first.

Then someone asks for an API by Friday. Another team needs RabbitMQ. And after you compile the model, **how do you know it still gives the same answer?**

**Axicon turns a computer vision experiment into a service and checks it against your research.** Keep the prediction code. Give the service a way to fetch pixels. Replay the same examples through the API before anyone depends on it.

[Replay a request, compare releases and plan capacity](docs/release-tools.md) · [Claude and MCP](docs/release-tools.md#agent-workflow)

## Ship this model

[Try the original SAM notebook](examples/ship/README.md) with Python 3.12+ from this checkout.

~~~sh
python -m pip install -e '.[studio,video]'
axicon studio --root /path/to/trusted/workspace
~~~

1. **Scan the research folder.** Open **Studio → Ship** and choose **Scan folder**. For [supported notebooks and packages](benchmarks/tasks/discovery.md), Axicon proposes a checkpoint, an example and an inference path. Resolve any ambiguous choices.
2. **Click Ship this model.** Review the code first. Axicon runs the selected cells, builds the service and starts a local API.
3. **Compare the answers.** Did the same box prompt produce the same mask? Inspect the [replay results](#what-the-tests-actually-show). With a team catalog, generate a service repo, integration contracts, GitLab CI and OpenShift manifests. Your team approves the rollout.

## What happens after the demo?

| The next question | Where to start |
| --- | --- |
| “Can our clients send an image ID instead of a 2 GB file?” | [Read only the requested pixels](docs/runtime.md) from S3, NFS or an image API. |
| “Can it follow a camera when the frame rate drops?” | [Run multiple streams](#take-the-video-path) and track motion using frame timestamps. |
| “Can we make it faster without losing accuracy?” | [Compare NVIDIA AITune candidates](docs/operations.md#automatic-nvidia-aitune) against a quality budget and the service SLA. |
| “Can a model double-check uncertain detections?” | [Send selected crops to a VLM](docs/vision.md) through vLLM or a compatible API. |
| “The request failed. Was it the model?” | [Trace the request](docs/trace.md) through pixel retrieval, inference and delivery. |

> **Using Claude Code or Codex?** Start with [AGENTS.md](AGENTS.md). In your own research repo, run `axicon guide migrate` for the offline handoff workflow.

## Run your first tile

In a Python virtual environment, from this checkout, use a fresh directory name.

~~~sh
python -m pip install -e .
axicon init demo
cd demo
axicon validate
axicon benchmark -n 8
~~~

Look for `Warmup OK` and a sample with `"status": "ok"`. The sample mean should be about **32,828**. The starter creates a seeded GeoTIFF, a request, an agent brief and a working model. No GPU, queue or cloud account required.

Here is the entire prediction method in the generated service.

~~~python
from axicon import VisionModel

class Model(VisionModel):
    def predict_batch(self, x):
        return {"mean": x.mean(axis=(1, 2, 3))}
~~~

`x` has shape **[batch, channels, height, width]**. Averaging the last three axes keeps one answer per request. Try averaging all four and the batch contract breaks.

<details>
<summary><b>Send the same request over HTTP and watch the dashboard</b></summary>

Run `axicon serve` in demo/. In a second terminal in the same directory run the following.

~~~sh
curl -fsS http://127.0.0.1:8080/v1/predict -H 'Content-Type: application/json' --data-binary @request.json
curl -fsS http://127.0.0.1:8080/ready
~~~

Open [the local dashboard](http://127.0.0.1:8080/dashboard). Check the request count and stage timings. In a commissioned environment the protected dashboard can be exposed through an OpenShift Route. Studio is a separate local research tool.

</details>

## Why did the mean fall from 32,828 to 1,544?

Move the request to the bottom-right corner. The model still gets a 128 × 128 array. Only 784 pixels actually belong to the image. The rest are padding.

[**Trace the request**](docs/trace.md) → Fix the mean using the validity mask, check the result against Rasterio, then replace the file reader with an HTTP source that refuses large crops. All three steps run locally.

~~~mermaid
flowchart LR
    A["HTTP or RabbitMQ"] --> B["Image streamer"]
    B --> C["Preprocess"]
    D["Video streams"] --> E["Decode and buffer"]
    E --> C
    C --> F["Batch inference"]
    F --> G["Decode results"]
    G --> H["JSON or events"]
    B -.-> I["Metrics"]
    F -.-> I
    E -.-> I
~~~

**A tile crosses the network as metadata.** The worker reads the pixels from S3, NFS, a crop API or a registered connector. If a crop is too large, the HTTP reader can split it, fetch the pieces concurrently and reassemble the original window before inference. [See when parallel reads help and when they hurt](benchmarks/parallel_fetch.md).

## Take the video path

**Bring the recording you already have.** [26 recognized extensions](docs/video.md#recording-formats) cover camera footage, browser exports and research archives. Keep the original WebM, MOV or transport stream through discovery and CI replay.

[![Find the lime cars • Open the reproducible video project](docs/assets/traffic.svg)](examples/launch/README.md)

[Run the launch demo](examples/launch/README.md) to generate a six-second clip, find vehicles by color and inspect the boxes in JSONL. Then try a [real recording](docs/video.md), [multi-stream CPU benchmarks](benchmarks/video-results/README.md) or [tracking with ByteTrack](benchmarks/tasks/README.md).

## Bring your own research

| Starting point | First step | What to check |
|---|---|---|
| A notebook and helper scripts | [Choose the right inference cell](examples/notebook/README.md) | Preprocessing and output meaning |
| Classical Python or NumPy | `axicon init filters` | NCHW, valid pixels and output order |
| A PyTorch classifier | [Reproduce the MNIST migration](benchmarks/mnist/README.md) | Normalization, logits and held-out accuracy |
| A custom image transform | [Follow the SRCNN example](benchmarks/srcnn/README.md) | Pixel-level equivalence |
| Detection, masks, dense flow or tracking | [Convert a supported model package](benchmarks/tasks/README.md) | Task-specific outputs and temporal order |
| An existing CUDA or Triton deployment | [Choose a runtime](docs/runtime.md#hardware-and-streaming) | Device compatibility, precision and latency |

### Give this task to an agent

In the research checkout, run `axicon install-skill --claude` for Claude Code or `axicon install-skill` for agents using .agents/skills. In Claude Code invoke `/research-to-axicon` with the folder and goal. The SDK and generated services use CLAUDE.md to load the same AGENTS.md instructions. The SDK checkout already includes the workflow. Then give your agent a concrete goal.

> Inspect this directory without executing the notebook. Find the inference path used for the published results. Preserve the original code. Show me only unresolved choices, then build a separate service and compare it against independent examples. Report mismatches and p95 before proposing deployment.

[Read the workflow](axicon/SKILL.md) · [Browse the task guide](axicon/GUIDE.md) · [Open the Hebrew handoff exercise](examples/notebook/Axicon-Handoff.html)

For a visual workflow, install `python -m pip install -e '.[studio,video]'` from the SDK checkout and run `axicon studio --root /path/to/trusted/workspace`. [Studio](docs/studio.md) supports inspection, conversion, evaluation and catalog selection. Review code and weights before importing them.

## What the tests actually show

| Upstream model | Compared output | Local CPU replay |
|---|---|---:|
| RF-DETR Nano | Boxes, classes and scores | [2/2 images](benchmarks/tasks/detector.json) |
| SAM ViT-B | Mask and score for point and box prompts | [2/2 images](benchmarks/tasks/masks.json) |
| RAFT Small | Dense pixel displacements | [2/2 pairs](benchmarks/tasks/flow.json) |
| RF-DETR + ByteTrack | Detections and track IDs | [12/12 frames](benchmarks/tasks/tracking.json) |

These are small regression fixtures. Measure accuracy and sustained load on your own distribution and hardware. [Reproduction and tolerances](benchmarks/tasks/README.md) · [CPU and streaming results](benchmarks/README.md)

## Ship a reviewable service

~~~mermaid
flowchart TD
    A["Reviewed inference path"] --> B["Local service repo"]
    C["Team catalog"] --> B
    B --> D["Integration replay"]
    B --> E["Production replay"]
    D --> F["Separate reports and contracts"]
    E --> F
    F --> G["Review and approve"]
    G --> H["OpenShift rollout"]
    H --> I["Service and dashboard"]
~~~

`axicon commission` creates a standalone Git repository or submodule. Each environment gets its own bindings, consumer contract and CI comparison. A protected deployment job can apply the manifests after approval. Provision secrets, runners, package mirrors, test data and cluster access before rollout.

[Deployment checklist](docs/operations.md) · [Team catalog](examples/organization/catalog.yaml) · [Answer file](examples/organization/answers.yaml) · [Troubleshooting](axicon/GUIDE.md#debug)

<details>
<summary><b>More places to explore</b></summary>

- [Runtime settings and messaging](docs/runtime.md) · [Video tuning](docs/video.md) · [Studio and research metrics](docs/studio.md)
- [Agent instructions for SDK contributors](AGENTS.md) · [Classifier CI](ci/classifier.yml) · [Model CI](ci/model.yml)
- [Researcher roadmap בעברית](docs/researcher-roadmap.md) · [Fetch benchmark code](benchmarks/parallel_fetch.py)

</details>
