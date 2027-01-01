# Axicon • start here

Axicon turns a computer vision inference routine into an image or video worker. This repository is the **SDK**. A service is a separate directory with axicon.yaml and an entrypoint. Run service commands there. Keep models, fixtures, credentials and generated service repositories out of SDK commits.

**Context budget** — read one row below, its linked guide and the relevant test. Open implementation files only for an actual SDK change or unexplained behavior. In an installed environment use `axicon guide TOPIC`. For exact types run `axicon guide --schema request`, `--schema config` or `--schema answers`. Those commands work without a project.

| User intent | First read | Code boundary if needed | Focused test |
|---|---|---|---|
| Start a component | [start](axicon/GUIDE.md#start) | starter.py, cli.py | test_guides.py |
| Convert research | [migrate](axicon/GUIDE.md#migrate) | research.py, intake.py, convert_task.py | test_handoff.py, test_lab.py |
| Implement inference | [model](axicon/GUIDE.md#model) | __init__.py, engine.py, native.py | test_axicon.py |
| Deploy a vision-language model | [Vision guide](docs/vision.md) | vlm.py, vision_config.py, vision_ci.py | test_vision.py |
| Fetch a tile or add a connector | [pixels](axicon/GUIDE.md#pixels) | pixels.py, fetch.py, preflight.py | test_fetch.py, test_streams.py |
| Handle requests and queues | [trace](docs/trace.md) | service.py, observe.py | test_axicon.py |
| Process streams | [video](axicon/GUIDE.md#video) | video_io.py, video_runtime.py, video_state.py | test_video.py |
| Benchmark or certify | [verify](axicon/GUIDE.md#verify) | optimize.py, video_tune.py, certify.py | test_lab.py, test_hardware.py |
| Change Studio or deploy | [operations](docs/operations.md) | studio.py, organization.py, deploy.py | test_handoff.py |
| Investigate an incident | [debug](axicon/GUIDE.md#debug) | Start with the failed stage only | Reproduce locally first |

Implementation paths are under axicon/. Tests are under tests/. For research handoff follow [the migration workflow](axicon/SKILL.md) and [the worked notebook](examples/notebook/README.md). Retain existing user edits. Never import an unknown training script just to identify its model.

## Contracts worth protecting

- Raster requests identify an immutable revision and a tile in pixel coordinates. YAML size is [height, width]. Request windows name width and height. Bands are one-based. Tile pixels are CHW, validity is boolean HW. A partial read must never produce a plausible prediction.
- Tensor inference preserves the leading batch dimension and per-request order. Decode ragged results per item. Native protocols use a separate dispatch. Put mutable state in a video session, never in shared model fields.
- Distinguish local parity, labeled accuracy, throughput and actual deployed behavior. Record measured scope, configuration, units, skipped checks and evidence. Preserve gold data. Do not tune on holdout.
- Installing, converting, packaging, commissioning and rolling out are separate actions. Confirm authorization before publishing or changing a running service.

## Verify an SDK change

Use Python 3.12+, a clean environment and compatible Torch wheels. From the SDK root run `python -m pip install -e '.[test,studio,video]'`. For a focused run use `pytest -q tests/test_guides.py` or substitute the mapped file. Before a broad release run the following.

~~~sh
pytest -q -rs
ruff format --check axicon tests example examples benchmarks
cmp axicon/SKILL.md .agents/skills/research-to-axicon/SKILL.md
python -m pip wheel --no-deps . -w dist
~~~

The CI file is .gitlab-ci.yml. A disposable RabbitMQ URL in AXICON_TEST_RABBIT and physical CUDA runners enable extra checks. Never point tests at operational queues. When the CLI changes, update the corresponding topic in axicon/GUIDE.md, shipped with the wheel. Keep the two migration instructions identical and test the generated project as well as the SDK.
