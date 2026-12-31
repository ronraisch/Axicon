# Axicon video guide

## From checkout to live dashboard

~~~sh
pip install '.[video]'
axicon init my-video --video
cd my-video
export CAMERA_1=/absolute/path/to/a/recording.mp4
axicon validate
axicon video --output results.jsonl
axicon optimize-video --search search.yaml
axicon serve
~~~

Open http://127.0.0.1:8080/ for the live table. The API also provides /status, /ready, /live and /metrics. A replay ends at EOF. Use video.mode live only for continuous sources. Serve runs the configured streams automatically, without accepting arbitrary URLs from HTTP. It does not expose the raster prediction route in video mode. Add --backend torch or --backend cuda at initialization and install the relevant extras. For trackers install the tracking extra in place of video so only one OpenCV distribution owns cv2. Include system OpenCV runtime libraries in the base image. For device tensors pin TorchCodec separately to match Torch, FFmpeg and the driver. For s3:// use the s3 extra. Never put credentials in versioned YAML.

## Configuration

~~~yaml
name: dock-cameras
version: "1"
entrypoint: algorithm:Detector
sources: {}
engine: torch
device: cuda
weights: detector.pt
batch: 4
capacity: 8
wait_ms: 8
size: [384, 640]
dtype: uint8
bands: [1, 2, 3]
max_drop: 0.005
video:
  mode: live
  streams:
    north: {uri: 'env://NORTH', priority: 2}
    east: {uri: 'env://EAST', roi: [12, 6, 960, 540]}
  decoder: auto
  decode_threads: 1
  policy: adaptive
  fps: 10
  min_fps: 2
  buffer: 4
  latency_ms: 300
  stale_seconds: 10
  reconnects: 5
  reset_seconds: 10
  window: 1
  stride: 1
  tracker: byte
  clips_dir: /data/clips
  pre_seconds: 2
  post_seconds: 3
  checkpoint_dir: /data/state
  sink: rabbit:video.results
~~~

The example requires matching model code, installed tracker extras, writable storage and an existing output queue. Omit unneeded options. The example in examples/video is runnable without weights.

- PyAV accepts local/NFS paths, HTTP media, S3 via fsspec, and RTSP over TCP. For a custom API set uri to plugin:module:function. The synchronous generator receives (config, camera_id, epoch), yields Frame objects in presentation order and must close native resources in finally. Plugins own authentication, I/O deadlines and conversion to model dimensions.
- Frame.pixels is RGB CHW uint8 at the configured size. Override preprocessing for model-specific normalization and aspect ratio. Built-in resize stretches the requested ROI. Use origin, original_size and the configured ROI to undo scaling. Timestamp is seconds relative to the stream start plus camera.offset. For PyAV, pts and time_base preserve media timing when available. start seeks back to a keyframe and skips earlier presentations. Missing PTS uses nominal FPS. index is local to a decode epoch. A reconnect starts a new epoch. Deduplicate downstream with a run ID, source, epoch and timestamp.
- auto prefers NVDEC for a CUDA model with a compatible PyAV build and falls back to CPU during initialization. nvdec explicitly requests hardware. The PyAV RGB path downloads frames. torchcodec supports recorded inputs and keeps full-resolution tensors on CUDA for Torch models if available. Quality thumbnails, model outputs, CPU tracking and clips can still transfer data. This is not end-to-end zero-copy. Monitor NVDEC utilization externally with NVIDIA metrics.
- process_all blocks the decoder when full. latest supersedes pending frames. fixed_fps samples on media timestamps. adaptive reduces sampling based on queue occupancy. deadline evicts on overflow and discards expired frames before inference. motion_based uses thumbnail mean absolute difference and periodic refresh. Optional deduplicate compares grayscale thumbnails and is approximate. Counting or tracking tasks should start with process_all. Live sources may drop frames upstream.
- One bounded FIFO per stream feeds a weighted round-robin batcher with at most one item per source per batch. Optional sync_ms matches timestamps within tolerance and discards lagging frames. Use a common calibrated timebase and one batch slot per camera. Synchronized processing stops at the shortest input. No NTP/PTP clock estimation is performed.
- window and stride count sampled frames. Override preprocess_window(frames) or receive a stacked temporal axis before channel. Each camera owns create_state() output. consume(outputs, frame, state) receives delta and skipped since the last inference. Use video.heads mapping names to module:function(raw_outputs, frame) for multiple consumers of a shared decode and backbone. Optional fast_model is a compatible second entrypoint using the same runtime, weights contract and output schema. It is selected at 75% queue occupancy. Validate both paths.
- tracker byte or bot expects result.detections with xyxy, score and class_id in resized frame coordinates. BoT-SORT uses camera motion compensation with no automatic ReID download. Returning an event string groups a single active label per stream. Clips are bounded by clip_frames and contain processed RGB frames only, without audio. A long event can be split. Actual pre-roll depends on retained frames. Files are finalized by atomic rename.
- A checkpoint atomically persists JSON model state per component, version and camera. It is restored only within reset_seconds. Use one active owner per camera with a writable persistent volume. Tracker internals, input offsets, pending frames and delivery confirmations are not checkpointed. The Deployment uses one replica with Recreate. Scale by assigning disjoint camera sets to separate deployments. No distributed leases or transparent live migration.
- Output targets are a new JSONL file, HTTP(S) POST, or rabbit:queue with AMQP_URL, mandatory routing and publisher confirms. HTTP transport retries can duplicate delivery. Sink failures propagate. Missing sink means metrics only. Deploy behind an authenticated gateway. No broker input or replay-safe transactional outbox is assumed.

## Choosing settings

Use examples/video/search.yaml for offline replay or examples/video/streams.yaml with mode paced for capacity. Provide two distinct recordings. Run from the service directory. Axicon tries a bounded Cartesian grid of batches, buffers, decoders, threads, rates, engines and stream copies. Optuna evaluates the full grid when it fits the budget. Larger spaces use seeded TPE sampling, which can repeat candidates. Reports are sorted in configuration order and preserve the trial index. Copies duplicate inputs for load testing only. The winner retains the original camera set.

Offline ranks aggregate FPS. Paced replay limits arrivals by media time and ranks the number of streams passing min_realtime and the worst stream latency. Each trial must pass every repeat. P95 covers post-decode waiting and compute, not capture-to-sink latency. Recording samples are bounded in frames, but full prediction records are retained for scoring. Use small outputs for tuning. Sinks, clips and state persistence are disabled during search. Validate their cost separately.

Without an evaluator all output records must match exactly. To search sampling rates supply evaluator: quality:evaluate with a function taking (original_camera_id, rows, labels_path) and returning normalized higher-is-better metrics. A drop exceeding max_drop on any camera rejects a trial. Frame recall, IDF1 and event precision require trusted labels. Supply holdout and holdout_labels to recheck on separate material. Keep recordings disjoint by session. The output folder contains trials.json, report.html, axicon.yaml and, on held-out success, holdout.json. The CI template requires holdout.json. Review the replay winner before setting mode live.
