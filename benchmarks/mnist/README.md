# End-to-end Torch classifier

Use a fresh trusted checkout of [pytorch/examples](https://github.com/pytorch/examples/tree/main/mnist), with matching CPU Torch and torchvision and the Axicon studio extra installed. The fixture script uses the upstream Net and the original evaluation transform. Set AXICON to the absolute path to this SDK checkout. From the upstream mnist directory run the following commands.

~~~sh
OMP_NUM_THREADS=3 python main.py --epochs 1 --log-interval 100 --save-model
python "$AXICON/benchmarks/mnist/fixture.py"
axicon inspect .
axicon convert main.py:Net mnist_cnn.pt service --size 28 28
cd service
OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 axicon release ../tune.npz ../holdout.npz
~~~

For the HTTP test copy the two fixtures to service/ or adjust the fixture path in http_check.py. Start axicon serve in service/release/image and run the following in a second shell in that same directory. Use a disposable copy because the check creates local inputs and request metadata.

~~~sh
python "$AXICON/benchmarks/mnist/http_check.py"
~~~

The original trainer scored 9837/10000 after one epoch. We used test samples 0–127 for candidate selection and 128–639 for independent conversion checks. These are regression checks on public test data. They do not establish new research results. Of 512 held-out classifications, 504 were correct and none changed between research, the extracted model and the selected ONNX Runtime adapter. The original research tensors were generated independently from the adapter. Torch and torchvision were removed from the ONNX service requirements. A separate run through Studio's Gradio API reproduced zero changed classes.

The recorded CLI run on CPU selected batch 8 from 12 trials and measured 2495 tiles/s and 5.35 ms batch P95 including preprocessing and output conversion. A first run selected batch 4 at 2483 tiles/s. In http.json the lean adapter handles 512 PNG requests at concurrency four, including file reads, scheduling and loopback HTTP. The earlier Torch-dependent package measured 233 requests/s and the lean rerun 164. They ran under different host loads. Do not infer a runtime speedup from package size. A failure drill sent 80 requests to a gateway with a deliberately unavailable 100% candidate. All returned 200 via stable, the rollback window closed after 50 failures and replay of those 50 against stable succeeded. The local OTLP receiver accepted traces and an isolated MLflow SQLite experiment captured the report.

Raw recordings, fixtures, weights and the database are excluded. See summary.json, trials.json, http.json, rollback.json and release.html. The archived trials predate the addition of device labels to individual rows.

We also installed the 0.5 wheel and generated requirements into a fresh venv, verified pip check, asserted torch was absent, warmed the service and repeated the HTTP check with a separate client. All 512 predictions matched, at 167 requests/s and 34.6 ms P95. See isolated-http.json.
