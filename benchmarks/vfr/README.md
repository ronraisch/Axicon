# How source time affects association

The reference is a fixed step per delivered frame. The comparison uses the actual media time. Both use the same images, detections, nominal rate, default one-second retention and tracker version (2.7.2). Earlier Axicon already passed timestamps. The fixed-step control deliberately disables them to isolate timing.

| Clip | Detections | Tracker | IDF1 fixed → timed (%) | ID changes fixed → timed |
|---|---|---|---:|---:|
| OpenCV vtest | All | ByteTrack | 66.67 → 82.47 | 4 → 1 |
| OpenCV vtest | All | BoT-SORT | 68.75 → 67.35 | 3 → 2 |
| OpenCV vtest | Masked | ByteTrack | 58.82 → 76.40 | 4 → 1 |
| OpenCV vtest | Masked | BoT-SORT | 61.36 → 64.44 | 3 → 2 |
| Intel people | All | ByteTrack | 97.87 → 97.87 | 0 → 0 |
| Intel people | All | BoT-SORT | 100 → 100 | 0 → 0 |
| Intel people | Masked | ByteTrack | 88.37 → 88.37 | 0 → 0 |
| Intel people | Masked | BoT-SORT | 90.91 → 90.91 | 0 → 0 |

The outdoor BoT-SORT run kept 33 globally correct matches in both conditions. Timing assigned two more boxes to identities outside the optimal pairing. This lowered IDF1 even with fewer changes.

## Scope and reproduction

Use the [two original clips](../video-results/README.md#reproduce), named people.mp4 and vtest.avi. Install the tracking and video extras and SciPy. Run `python benchmarks/vfr/compare.py /path/to/clips` and compare with [results.json](results.json). Input hashes and selected annotations are in the script.

We manually marked three people on 25 selected frames per clip (74 visible person observations). The source recordings have constant FPS. Subsampling in repeated steps of 1, 1, 1, 5, 1, 2, 1 and 7 original frames produces variable intervals while preserving original timestamps. The masked condition removes detections on sampled frames 6, 7, 14 and 15, indexed from zero. Other people in the scene are excluded. BoT-SORT uses real pixels for camera motion. ByteTrack operates only on boxes.

We feed the same hand-labeled boxes to both trackers as controlled detections. Each returned box matches an input exactly. Unassigned IDs count as missed. IDF1 uses the maximum one-to-one identity overlap over the whole clip, with twice the matched count divided by total labeled and assigned boxes. Changes count switches between consecutive assigned IDs for each labeled person, including after misses. This small test isolates association, excludes detector errors, and cannot estimate performance on a full MOT benchmark.
