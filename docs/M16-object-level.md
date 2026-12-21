# M16: Detection per object across the frames of a scene

Date: 2026-12-21. Prompted by an internal review question (Sibel Hoca, JOE draft): is the operating
point, at which about a third of the annotated objects have no detection in a given frame, sufficient
for a vehicle that is to locate and recover debris?

## Method

- **Object instances.** Within each reconstructed scene (`splits/scene_folds_v1.json`, `group`), the
  frames have matching box layouts by construction. Annotated non-Wall boxes of different frames are
  linked when they have the same class, IoU >= 0.5 and are each other's best match (union-find over
  all frame pairs of the scene). Each chain is one object instance: 226 objects, of which 125 appear
  in more than one frame (median 9 frames) and 101 belong to single-frame scenes.
- **Operating point.** Exactly as Table IV of the paper (`review_b.b1`): one score threshold per run,
  chosen on the run's validation fold to maximize detection F1 at IoU 0.5 over all classes.
- **Scoring.** In each test frame a box is detected if some detection above the threshold overlaps it
  with IoU >= 0.5 (any class), and correct if the highest-scoring such detection has its class.
  Per object: detected in at least one of its frames, and in at least half of them.
- **Models.** Det-S (refined, equal-cost nested estimate; int8 simulation), refined Det-W (int8
  simulation), pretrained YOLOv8n, YOLO11n, SSDLite and NanoDet-Plus-m (fp32). Three seeds, five
  test folds pooled per seed; mean +- sd over seeds.
- **Check.** The per-frame values reproduce Table IV exactly (Det-S 65.4% detected = 100 - 34.6,
  60.9% correct; refined Det-W 67.0% correct; YOLOv8n 65.2%).

Code: `bench/object_level/object_level.py`; results: `bench/object_level/object_level.json`.

## Results

| Model | Per frame | Multi-frame objects, >= 1 frame | >= half | Single-frame objects | Correct per frame | Correct, multi-frame >= 1 |
|---|---|---|---|---|---|---|
| Det-S | 65.4 | 79.5 +- 1.2 | 65.6 +- 2.4 | 76.2 +- 2.0 | 60.9 | 74.4 +- 0.8 |
| Det-W, refined | 71.1 | 83.7 +- 2.3 | 72.5 +- 4.0 | 78.9 +- 2.3 | 67.0 | 79.5 +- 2.8 |
| YOLOv8n | 70.4 | 86.1 +- 0.5 | 75.5 +- 1.7 | 81.8 +- 2.1 | 65.2 | 81.3 +- 0.9 |
| YOLO11n | 71.2 | 85.1 +- 0.9 | 74.1 +- 4.4 | 79.5 +- 0.6 | 63.4 | 80.5 +- 0.9 |
| SSDLite | 68.7 | 85.6 +- 2.4 | 73.9 +- 3.7 | 74.6 +- 5.1 | 62.7 | 81.1 +- 0.9 |
| NanoDet-Plus-m | 68.5 | 84.8 +- 2.8 | 70.7 +- 5.2 | 79.9 +- 4.1 | 63.5 | 79.2 +- 2.1 |

Repeated views raise the share of objects found from about two thirds per frame to about four
fifths per object, but Det-S still misses about a fifth of the multi-frame objects in every frame
(the reference detectors 14 to 15%).

## Limitations

- The frames of a scene are near-identical views of a static arrangement, so the repeated chances are
  strongly correlated; a vehicle passing an object from different directions would see more varied
  views, and this analysis does not estimate that.
- Object chains follow the scene-reconstruction matching rule; objects that move between frames or are
  only partly matched can be split into several instances.
- Single-frame scenes have one chance only and are reported separately.
