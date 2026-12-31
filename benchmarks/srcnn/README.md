# Super-resolution handoff

Run in a fresh clone of [yjn870/SRCNN-pytorch](https://github.com/yjn870/SRCNN-pytorch) with the upstream x3 checkpoint saved as net.pth and a reviewed copy of test.py, models.py, utils.py and data/. Install Axicon with studio. Set AXICON to the absolute path to the SDK checkout.

~~~sh
OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1 python "$AXICON/benchmarks/srcnn/run.py"
~~~

This is an explicit VisionModel adapter. The original test script makes bicubic inputs and reference images. Axicon takes the bicubic RGB pixels, converts to luminance, runs the network, merges chroma and returns RGB through the packaged FastAPI app via TestClient. The script writes a disposable service context. Do not ship its test inputs or actual.npy.

The first experiment used a 255×255 crop of the full zebra output for tuning. Running convolutions before cropping gave the reference more edge context than the service and only 95.63% channel agreement on tuning. The ONNX winner still matched every held-out butterfly pixel in initial.json. We corrected the order in run.py by cropping both originals to 256×256 before the upstream x3 preparation. The eager model then matched the tuning reference exactly.

In results.json the corrected run selected torch.compile. On the independent butterfly sample 65,016 of 65,025 RGB pixels matched exactly. Ten of 195,075 channel values changed by one uint8 level, within this example's explicit 0.0001 absolute channel-agreement budget. Use zero for strict equality. One tuning and one validation image are sufficient for this smoke test only. Returning full images as JSON lists dominates part of this workload. No speed or super-resolution quality claim follows from pixel agreement.
