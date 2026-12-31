# Find the lime cars

The launch film starts with a synthetic overhead road. You can reproduce the model inputs and boxes with a CPU and no checkpoint. The film adds camera motion and typography afterward.

From the SDK checkout in a virtual environment run the commands below. Keep outputs in a scratch directory.

~~~sh
python -m pip install -e '.[video]'
work=$(mktemp -d)
cp examples/launch/{algorithm.py,axicon.yaml,scene.py} "$work/"
cd "$work"
python scene.py
export CAMERA_1="$PWD/traffic.mp4"
axicon validate
axicon video --output boxes.jsonl
head -1 boxes.jsonl
~~~

**Expected:** 180 inferred frames, zero-based indices 0 through 179. In the first row look under `result.boxes`. Each box is [left, top, right, bottom] in the 720 × 720 input. The right and bottom edges are exclusive. Compression can shift individual pixels.

## What to look for

1. [scene.py](scene.py) renders moving traffic. The generator knows the vehicle positions. The detector sees only the decoded recording.
2. [algorithm.py](algorithm.py) thresholds RGB paint in preprocess. predict_batch preserves one mask per frame. postprocess uses the external contours to avoid counting a roof inside an outline as another vehicle.
3. [axicon.yaml](axicon.yaml) selects offline replay and process_all. Axicon reads the stream, schedules batches and emits timestamped rows. The model does not assign tracking IDs.

**Try breaking it.** Change the width cutoff from 16 to 30 and replay into a new file. Why do the vehicles disappear even though all frames are still inferred? Inspect the width of a first-frame box. This separates transport health from model behavior.

The color rule is specific to this illustration. For real tracking see [the RF-DETR and ByteTrack comparison](../../benchmarks/tasks/README.md).
