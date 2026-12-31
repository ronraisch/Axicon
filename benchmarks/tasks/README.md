# Local CPU comparisons

These small regression checks use real upstream inference and identical ordered inputs. They do not measure statistical accuracy or sustained production capacity. The reference is direct library execution. Image services include local pixel reads and in-process HTTP. Video latency includes offline queueing after decode. Two CPU threads were used for the reference and tracking replay. A thread-count mismatch produced a coordinate difference of 0.00156 in tracking. Matching thread counts restored agreement without changing tolerances.

|Task|Matched|Evidence|
|---|---:|---|
|RF-DETR Nano detections|2/2|[report](detector.json)|
|Original SAM ViT-B, point and box|2/2|[report](masks.json)|
|Torchvision RAFT Small dense optical flow|2/2 pairs|[report](flow.json)|
|RF-DETR Nano and ByteTrack|12/12 frames|[report](tracking.json)|
|SAM notebook to commissioned component, same fixtures|2/2|[report](notebook.json)|

Install reviewed upstream sources [RF-DETR](https://github.com/roboflow/rf-detr) (tested 1.14.3), [SAM](https://github.com/facebookresearch/segment-anything), Torch 2.8 CPU, torchvision 0.23 and Axicon studio and tracking extras. Supply truck.jpg and groceries.jpg from SAM, Intel people-detection.mp4 as people.mp4, RF-DETR Nano COCO weights as rf-detr-nano.pth, sam_vit_b_01ec64.pth and raft_small_C_T_V2-01064c6d.pth as flow.pth. See reports for hashes. Keep data outside Git. Set DATA, RF and SAM to absolute paths of assets and the two reviewed checkouts.

```sh
export OMP_NUM_THREADS=2
for t in detector masks flow tracking; do
  python benchmarks/tasks/reference.py "$DATA" "$t" "gold/$t"
done
axicon convert "$RF" "$DATA/rf-detr-nano.pth" detector --task detection --size 256 384 --name detector --batch 2
axicon convert "$SAM" "$DATA/sam_vit_b_01ec64.pth" masks --task segmentation --size 256 384 --name masks --batch 1
axicon convert torchvision.models.optical_flow:raft_small "$DATA/flow.pth" flow --task dense --size 216 384 --name flow --batch 1
axicon convert "$RF" "$DATA/rf-detr-nano.pth" tracking --task tracking --size 432 768 --name tracking --threshold .3 --batch 1
```

From each generated service run axicon package and certify in the resulting image context with the corresponding absolute gold directory. Set cpu_threads to 2 for tracking and use a 120 second request timeout for SAM. The reference script contains model-specific research calls. Production dispatch uses shared protocols. The notebook example uses the same two fixtures for a second local run, with the production stage label. No cluster was contacted.
