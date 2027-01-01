# One service per vision task

Run a detector with Torch, TensorRT or Triton. Use a generation server for image-to-text. A model can have its own endpoint and still benefit from continuous batching across callers. To switch frequently between independent checkpoints, keep both loaded and route upstream by trusted source metadata. The endpoint binding here is fixed per worker. A supported preloaded LoRA can be selected by its served name.

## Try a service

Install the SDK with `pip install -e '.[vlm]'` from the checkout. Choose an approved image-capable endpoint. The OpenAI Python SDK runs inside the CPU worker. No local vLLM or CUDA installation is needed for a shared endpoint.

```bash
axicon init road --backend vllm
cd road
export AXICON_VLM_URL=https://vision.example.invalid/v1
# Inject AXICON_VLM_KEY from your secret store.
# Set vision.endpoint to the served ID in axicon.yaml.
axicon benchmark -n 8
axicon serve
```

The generated image is synthetic. Replace it before evaluating quality. For other compatible servers choose `--backend openai`. Both use streaming Chat Completions with inline PNG data, no redirects and no automatic SDK retries. The public service still accepts metadata at POST /v1/predict or RabbitMQ. Pixels go only to the configured model endpoint. Use the sample request.json with an optional question. For direct Python use pass RGB HWC uint8 arrays.

```python
from axicon import VLM
from pydantic import BaseModel

class Answer(BaseModel):
    found: bool
    explanation: str

def review(rgb):
    with VLM("vision-large") as model:
        return model.ask(rgb, "Is there a white truck?", Answer)
```

Reuse the client across requests. Async callers can await model.aask. Nonstop completions, refusals and invalid structured responses fail closed. Confirm supported response formats, template, image limits and label conventions for each checkpoint.

| vision.task | Additional input | Result |
|---|---|---|
| vqa | fixed prompt or request question | answer |
| captioning | optional prompt | answer |
| visual_classification | classes list | label |
| visual_verification | fixed prompt | found and explanation |
| grounding | prompt or question | boxes in tile xyxy pixels from normalized coordinates |
| visual_comparison | second image reference in pair | answer |
| video_qa | --video, prompt, video.window | answer per window, sampled images in temporal order |
| structured_extraction | output object JSON schema | result validated locally |
| embedding | image and optional text | embedding vector via the vLLM multimodal messages extension to /embeddings |

Video uses PyAV. This path does not send audio, raw video URLs or timestamps to the model. Checkpoints must understand multiple images. It does not assume all OpenAI servers support multimodal embeddings. For strict JSON schemas require all properties and close objects with additionalProperties false.

## Verify uncertain detections

Add the following to an RGB uint8 detector returning detections with score and xyxy. Keep its original engine and entrypoint.

```yaml
vision:
  endpoint: vision-large
  task: visual_verification
  prompt: Is this a pickup truck?
  verify_below: 0.7
  context: 1.5
  max_crops: 12
  profile: {long_edge: 768, max_tokens: 96, concurrency: 4}
```

Boxes below threshold are expanded about their center, clipped to the tile and checked concurrently. Original detections stay in order. Read verification.found and verification.explanation on reviewed rows. Excess uncertain rows get verification_skipped. High-confidence rows bypass the VLM. A failed check fails the request. For video, verification annotates output after tracking and does not alter tracker state.

## Bind the deployment

Use the models section of examples/organization/catalog.yaml. Commission copies only the selected alias. Each stage has its own model ID, HTTPS URL ending in /v1 and optional Secret containing AXICON_VLM_KEY. A Triton detector also requires triton_secret referencing TRITON_URL. Use a CPU budget for a remote-only worker. Choose independent names for the satellite service and the aerial service.

For a dedicated vLLM container replace a stage binding with a model and server. Supply a reviewed image digest, a compatible node product and a read-only PVC containing the complete model at its root. Example only, replace the tag with your validated version.

```yaml
production:
  model: vision-large
  server:
    image: vllm/vllm-openai:v0.14.0
    pvc: vision-checkpoint
    product: NVIDIA-A100-SXM4-40GB
    cpu: 4
    memory_gi: 24
    parallel: 1
    sequences: 16
    utilization: 0.85
```

Each worker replica gets its own loopback sidecar and separate GPU allocation. A local GPU detector consumes another GPU. Check arbitrary UID support, node capacity, model license, driver and image compatibility before release. The image must accept vllm serve flags and provide Python for the health probe. The PVC path is /models. No public model route is created.

## CI and evidence

Install axicon-serving 0.8.0 on the protected compare runner and publish the wheel to the internal build index. Regenerate affected GitLab pipelines. Use the axicon-vlm and stage tags. Provide the normal stage SUITE and an independent TUNING directory or tuning/ child. Prefix all runner settings with AXICON_INTEGRATION_ or AXICON_PRODUCTION_.

- Shared endpoints require NETWORK naming an egress-restricted Podman network. Provide masked VLM_KEY when a secret is configured. Triton hybrids also need NETWORK and TRITON_URL.
- Dedicated runners need NVIDIA CDI and MODELS pointing to a root with one directory per PVC name. Match deployment hardware and immutable weights. The runner starts the server, waits for health, joins its network namespace and removes it after replay. Use isolated runners for GPU allocation.
- Calibration compares three service replays per profile. Defaults try smaller images and fewer sampled frames, shorter generations, higher client concurrency and, on a dedicated server, alternate GPU memory and sequence limits. The original remains preferred within 3% of its median throughput. For explicit trials set vision.candidates to a list of complete profiles. A dedicated profile can include a full server override with parallel, utilization, sequences and quantization. Only propose compatible checkpoints and hardware. No model conversion or guessing quantization formats.
- Tune on separate scenes. The job checks image IDs including pairs and identical video bytes, not scene similarity. Without tuning data it certifies the original. Provide expected fields and measured reference ms in every suite case. For nonzero quality budgets provide label on every case and an included quality_metric evaluator. Without that, use reference parity. For free answers evaluate meaning with a reviewed scorer or freeze structured labels. A malformed response cannot win.
- The selected image must pass the independent holdout and SLA. A rejected final candidate falls back to a fresh check of the original. A failed baseline blocks release. Review reports/<stage>/vision.json and comparison.json. Compare the same workload, concurrency and image sizes when interpreting throughput. First-token timing measures the upstream streaming call, after image encoding. The CI benchmark uses Axicon service replay rather than synthetic token throughput. Hybrid jobs tune the VLM path only. AITune is a separate detector workflow.
