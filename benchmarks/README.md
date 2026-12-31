# Axicon 0.2 verification

These results are local development measurements, not production capacity. Test data and runners are reproducible in this repository.

## Warm streaming

Run OPJ_NUM_THREADS=1 python benchmarks/streams.py. Median of three sweeps of 32 different 128×128 windows on the same 1024×1024 RGB file, one reader, after initial access. Decoded cache budget per thread was 0 or 16 MiB. Excludes cold decode, network and inference.

| File | Default GDAL only, tiles/s | Axicon cache enabled, tiles/s |
|---|---:|---:|
| JPEG | 1809.6 | 4920.3 |
| PNG | 2148.2 | 2732.0 |
| JPEG 2000 | 1802.2 | 3136.1 |

TIFF bypasses this cache. Timing fluctuations on that control are not an improvement claim.

## CPU inference

Run python benchmarks/cpu.py. Two convolution layers, ReLU, pooling, FP32 256×256 RGB, model and output handling only. Median of five runs of 20 iterations. Checked outputs against the single-thread reference with numerical tolerance.

| Threads | Batch 1 | Batch 4 | Batch 8 |
|---|---:|---:|---:|
| 1 | 928.1 | 808.7 | 369.5 |
| 2 | 1070.3 | 1128.8 | 520.3 |
| 4 | 1685.9 | 1878.7 | 704.5 |

Values are tiles/s. Retune on the target machine. A separate synthetic mean reduction test compared 21 candidate configurations including ONNX and compiled torch. Exact equality rejected 12 candidates.

## Storage tests

Run pytest -q tests/test_streams.py. Compare each crop with the full decoded file, including non-aligned offsets, reordered bands, masked edges and a real loopback HTTP server. Validated the same path on ext4 and tmpfs. For NFS use TMPDIR pointing at a dedicated writable test directory on the mount. No live NFS mount was available in the development environment.

For an isolated loopback Moto server or S3rver, install boto3 and start the emulator on 127.0.0.1. Use the following environment only with disposable local emulators. Tests create and clean up a random bucket.

~~~sh
export AXICON_LOCAL_S3_PORT=5190
export AWS_S3_ENDPOINT=127.0.0.1:$AXICON_LOCAL_S3_PORT
export AWS_ACCESS_KEY_ID=S3RVER AWS_SECRET_ACCESS_KEY=S3RVER AWS_REGION=us-east-1
export AWS_HTTPS=NO AWS_VIRTUAL_HOSTING=FALSE GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR
export NO_PROXY=127.0.0.1,localhost
pytest -q tests/test_streams.py -k test_windows
~~~

Both emulators passed 14 variants with caching on and off. This tests S3 range reads and pixel correctness, not real provider latency, IAM policies or distributed failure behavior. Physical CUDA tests, production Triton and broker connectivity require configured runners.
