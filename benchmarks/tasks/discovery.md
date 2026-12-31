# What exactly passed?

[CPU replay results and source hashes](discovery.json) from a fresh checkout-based run. The local checkpoints were renamed. No ship.yaml, answers, fixtures, or hand-written model adapters were provided. Studio generated the profile. A separate process executed reference inference before conversion. The image checks used the packaged service over loopback HTTP. Tracking used the offline video runner.

| Source used by the reference process | Selected task | Input | Matched |
|---|---|---|---|
| [TorchVision v0.23.0](https://github.com/pytorch/vision/tree/v0.23.0) | SSDLite detection | SAM truck image | 1/1 |
| Same checkout | Mask R-CNN instance segmentation | Same image | 1/1 |
| Same checkout | RAFT Small optical flow | First three frames from a people clip | 2/2 pairs |
| [Roboflow Trackers develop](https://github.com/roboflow/trackers/tree/develop) | ByteTrack and installed TorchVision SSDLite | 12 frames | 12/12 |

The direct reference process recorded imported module paths in fixtures/runtime.json. The runner used CPU Torch 2.8 and TorchVision 0.23.0. For the reference checkout the matching native extensions were staged from the installed CPU wheel, with image decoding through PIL and PyAV. The separate [PyTorch tutorials](https://github.com/pytorch/tutorials) tree also yielded a Mask R-CNN candidate from intermediate_source/torchvision_tutorial.py and a matching library replay. Its customized training head was not executed. Library replay alone does not establish research equivalence.

## Reproduce without a config

Install Axicon with studio, video and tracking extras and the trusted research dependencies. Use a separate disposable checkout per run, with its compiled dependencies built if needed. Place the desired local checkpoint and input at checkout root. Use official TorchVision default weights for each model, the truck JPEG from SAM or the Intel people clip described in [the task guide](README.md). For tracking, include only the detector weights and the video in the Trackers tree.

~~~sh
python benchmarks/tasks/discover.py /work/checkout detection
python benchmarks/tasks/discover.py /work/checkout detection --run
~~~

Replace detection with segmentation, dense or tracking. Use --choice with a printed candidate if necessary. Running executes trusted code. Existing profiles are never overwritten. The first command only lists candidates.

## Interpretation

The scanner parses notebook and Python syntax, import aliases, callable registries, package exports and registered default weight hash prefixes. It checks mask capability on a meta device. It prefers media at the root or in samples, images and videos. Custom weights require compatible builders and strict state loading. Unsupported custom transforms, heads, learned correspondence protocols and stateful trackers require a reviewed independent baseline. Use Collect entrypoints for a bounded local agent handoff. No remote agent executes automatically.

The default dense probe resizes to 384 × 216. Tracking uses the first twelve frames with ByteTrack. The sample is deliberately small. This checks conversion parity only, without a throughput or accuracy claim.
