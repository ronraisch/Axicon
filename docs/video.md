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

## Recording formats

Studio discovery, tracking references, service replay and CI split checks use the same [file list](../axicon/video_formats.py). Keep one recording named `video.<extension>` next to suite.json, for example `video.webm`. Preserve the original encoding. Do not rename a WebM to MP4. Camera URIs can have any name. PyAV probes the actual media and skips embedded cover art.

| Source | Example recordings |
| --- | --- |
| Cameras and broadcast | TS, MTS, M2TS, MXF, MJPEG, MJPG, raw H.264 and HEVC |
| Web and mobile | WebM, MP4, M4V, MOV, 3GP, 3G2, FLV, F4V, OGV |
| Archives and research | MKV, AVI, WMV, ASF, MPG, MPEG, VOB, IVF |

The CPU regression suite encodes short fixtures and runs two streams through the worker, checking ordered timestamps and output values. It covers H.264, H.265, ProRes, FFV1, VP8, VP9 and AV1 among others. OGV/Theora was decoded separately. File extensions are discovery hints. Codec availability, hardware support, seekability and timestamp quality depend on the media and the installed FFmpeg build. Raw streams without PTS use an estimated cadence. Use timestamped containers when timing matters. Playlists with external segments are not portable single-file fixtures. Event clips are still written as MP4.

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

## Variable frame rate

No input FPS configuration is needed for timestamped streams. For custom feeds yield frames in presentation order with timestamp in seconds. Use a separate epoch after a timestamp reset. Source time controls pacing and sampling. The arrival clock controls staleness and processing deadlines. A 25 → 5 → 50 FPS feed can coexist with a fixed 10 FPS camera.

- For every frame, choose process_all. For a 10 FPS sampling schedule choose fixed_fps and fps 10. No frames are synthesized when input slows down. For a time-dependent model use frame.delta (seconds since the previous delivered input), never a constant frame period. Window and stride remain frame counts.
- source_delta is the elapsed time between ordered source frames before sampling. source_fps is a rolling rate over the last second of media, bounded to 1,024 timestamps and retaining at least the last pair. A long interval therefore has a meaningful reciprocal. The first output after startup or a reset can have a null rate. Frame.fps uses the decoder hint until an interval is known. Trackers receive timestamps, but their initial frame-rate setting remains a hint.
- PyAV estimates missing PTS from the nominal rate and marks estimated_timestamp. Repeated or backward timestamps are dropped and counted as out_of_order. Gaps exceeding reset_seconds reset temporal state and rate estimation. Set that limit above the longest expected pause. A stopped source can retain its last measured rate, so check stale and active too.
- Compare source FPS in the stream inspector with throughput in the service header. Grafana exposes source rate separately from decode and inference throughput. Faster-than-real-time offline replay changes throughput without changing source FPS.

See tests/test_video.py for a generated VFR MP4, a simultaneous constant-rate stream, a sampling test and a live plugin with discontinuities.

### ByteTrack and BoT-SORT at variable frame rates

Use the tracking extra. Set `video.tracker` to `byte` or `bot`. Each session passes absolute source timestamps in seconds to trackers 2.7.2 or later within 2.x. The tracker uses elapsed time for motion prediction and lost-track expiry. Its nominal frame rate stays fixed during a session so that velocity units stay consistent. BoT-SORT receives BGR frames for camera motion compensation. ByteTrack only needs detections and timestamps.

Use `video.track_lost_seconds` to set how long a missing identity remains eligible for association (default 1.0). The upstream API accepts integer units of 1/30 second, rounded up here. For very short budgets a just-matched track can get the library's minimum grace of 1.5 nominal periods. Expiry is evaluated on updates. A reconnect or a gap exceeding reset_seconds resets the session regardless of the buffer. A matching ID still depends on the predicted location and association thresholds. Keep confirmation thresholds in frames and choose the time budget using annotated clips from the intended source.

See the [controlled VFR comparison](../benchmarks/vfr/README.md).
