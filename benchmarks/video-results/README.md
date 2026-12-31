# CPU replay and RTSP measurements

This test exercises transport, scheduling and an OpenCV workload. It counts connected regions after resize to 320×180, grayscale and Scharr filtering. It does not benchmark a neural detector or measure detection accuracy. Each stream opens its own decoder. The clips alternate across readers in the offline run. The 1-stream case uses only the first clip, so the workload mix changes between 1 and 2.

| Readers | Offline median total FPS | Worst P95 ms | Paced median total FPS | Worst paced P95 ms |
|---:|---:|---:|---:|---:|
|1|226.9|19.1|12.1|11.1|
|2|423.3|35.5|24.25|27.4|
|4|687.1|63.0|48.28|81.1|
|8|541.8|167.9|93.93|157.9|

P95 starts after decode and ends at inference processing, excluding camera capture, network transit and delivery. We take the largest per-stream P95 across repeats. Offline uses up to eight frames per batch, 120 frames per reader, three runs per row, 5,400 frames overall. Every run checks order, count, per-camera state and exact agreement in region counts for repeated inputs. Throughput peaked at four readers among these runs. Avoid assuming linear scaling.

Paced search uses copies of one 12 FPS input, 60 frames each, two repeats, batch and buffer 4. Eight was the largest candidate and met the configured 95% rate and 500 ms latency gates. On the separate 10 FPS recording, eight copies achieved 80.34 total FPS with worst P95 54.53 ms. These short runs are sensitive to startup and scheduling. The tests check agreement with the baseline, without labeled ground truth. Repeat on the intended hardware, full-resolution model, production sinks and longer diverse input before sizing.

## Reproduce

Use [Intel people detection](https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4) (H.264, 768×432) and [OpenCV vtest](https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi) (MSMPEG4V3, 768×576). Set CAMERA_1 and CAMERA_2 to their absolute paths respectively.

~~~sh
pip install -e '.[video]'
python benchmarks/video.py "$CAMERA_1" "$CAMERA_2"
cd examples/video
sed 's/mode: offline/mode: paced/' axicon.yaml > paced.yaml
axicon --config paced.yaml optimize-video --search streams.yaml --output capacity
~~~

## Local live test

Run MediaMTX v1.23.0 with mediamtx.yml in this directory and publish in another terminal.

~~~sh
ffmpeg -stream_loop -1 -re -i "$CAMERA_1" -an -c:v libx264 -threads 2 -preset ultrafast -tune zerolatency -g 12 -f rtsp -rtsp_transport tcp rtsp://127.0.0.1:18554/demo
~~~

In examples/video copy axicon.yaml to live.yaml, set video.mode to live, video.max_frames to 60 and replace video.streams with four camera IDs each pointing to the same publisher via uri. Run `axicon --config live.yaml video --output live.jsonl`. Four independent clients processed 240 of 240 decoded frames in 5.92 seconds including startup. Mean batch was 4 and worst P95 was 67.7 ms. This does not test four independent cameras or prove absence of upstream packet loss. See offline.jsonl, rtsp.json, paced.json and holdout.json alongside this report.
