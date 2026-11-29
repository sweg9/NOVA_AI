# light-yolo11n-hn2: ceiling-light detector for the dorm room

Model card (A-05) for the first trained light detector. Date: 2026-11-29.
Requirement: FR-02 (link a key to the light it runs). It finds the light that must change after a press.

| Job | Code | Model | Weights (git-ignored) |
|---|---|---|---|
| find ceiling lights | `lights/train/` | YOLO11n from COCO weights, 640 px, 1 class `ceiling_light`, best epoch 39 of 46 | `models/light-yolo11n-hn2.pt` |

The camera demo still uses the YOLO-World stand-in (`lights/finder.py`, `paths.light_weights`). Switching the finder to this model is a separate change.

## 1. Why this model

The YOLO-World stand-in, with the prompts of `lights:` in `settings.yaml`, does not find the room's LED panel. On the test video it found 0 of 14 lit panels (conf 0.15). A link check needs that panel: it is the light that changes after the room switch is pressed.

## 2. Training data

All frames show a home. Frames, labels and runs stay outside the repo in `paths.light_work` (C-05). The frame names and box values in the scripts are the only labels kept here.

**Sources.**
- Three phone videos of one dorm room (IMG_7944, IMG_7949, IMG_7950), 2 frames per second (`label_frames.py extract`): 656 frames.
- 94 frames with a person, laptop, TV, phone or book (COCO yolo11n) were left out.
- Light boxes are lit-blob proposals, checked on contact sheets (`finalize.py boxes`). The checked frame lists are `LIT`, `NEG` and `off_boxes.json`.
- Hard negatives: the RTAB-Map phone scan of the same room (`paths.scan_frames`), every frame checked by eye (`hard_neg.py`). The lit panel is boxed in 11 scan frames. Other lights (corridor tubes, entrance downlights) and bare ceilings near the panel were left out (`SKIP`).

**Splits.**
- Videos: split by burst, a run of neighbouring frames (`finalize.py write`). IMG_7950 is the test set. Val is four whole bursts holding lit, off and empty frames.
- Scan: blocks of 40 frames. Even blocks go to train and block 10 to val. Odd blocks are held out for the before/after count and never trained on.
- This run (`--v2`) repeats the lit scan frames ×8 and the lit video frames ×2. Without that, the first hard-negative run lost the close-up panels.

| Split | Images | Boxes |
|---|---|---|
| train (with copies) | 303 | 86 |
| val | 59 | 12 |
| test: IMG_7950 | 22 | 14 |
| held-out scan blocks | 187 | 5 |

## 3. Results

**Test video (IMG_7950, 22 frames).** Scored with the first trained run, `light-yolo11n`, against the stand-in. A light counts as found when a box has IoU > 0.5 with it.

| Model | Lights found | Extra boxes | Empty frames with a box |
|---|---|---|---|
| YOLO-World stand-in (conf 0.15) | 0/14 | 8 | 1/8 |
| light-yolo11n (conf 0.25) | 14/14 | 12 | 0/8 |

`light-yolo11n` scored mAP50 0.972 and mAP50-95 0.727 on test (Ultralytics val).

**Hard negatives (`hard_neg.py compare 0.4 --v2`).** Same conf 0.4 for both. Reproduced from this repo on 2026-11-29: same numbers.

| Set | Model | Lights found | Extra boxes | Empty frames with a box |
|---|---|---|---|---|
| held-out scan blocks | light-yolo11n | 2/5 | 423 | 139/182 |
| held-out scan blocks | **light-yolo11n-hn2** | **4/5** | **6** | **6/182** |
| test video | light-yolo11n | 14/14 | 3 | 0/8 |
| test video | **light-yolo11n-hn2** | 14/14 | **0** | 0/8 |

**Reading.**
- On the phone scan the first model boxed ceiling texture, windows and the AC: 423 extra boxes. Hard negatives take that down to 6.
- The test video is unchanged: every lit panel is found, with no extra box.
- The first hard-negative run (`light-yolo11n-hn`, no repeats) found 0 of 5 held-out panels at conf 0.2. That is why the lit frames are repeated in this run.

## 4. Training run

- `hard_neg.py train --v2`: yolo11n from COCO weights, 640 px, batch 8, seed 0, `mps`. Augmentation: rotation 10°, flip, brightness 0.5.
- 80 epochs were planned with patience 20. The run stopped after epoch 46.
- `best.pt` is epoch 39: val P 0.990, R 1.000, mAP50 0.995, mAP50-95 0.767. Val holds 12 boxes, so these numbers are coarse.

## 5. Regression check (A-06)

| Measure | Old | New | Verdict |
|---|---|---|---|
| test lights found | 14/14 | 14/14 | same |
| test extra boxes | 3 | 0 | better |
| held-out scan lights found | 2/5 | 4/5 | better |
| held-out scan extra boxes | 423 | 6 | better |

Old is `light-yolo11n` at the same conf. Against the YOLO-World stand-in, both trained models find every test panel and the stand-in finds none.

## Limits

- One room, one kind of light (a square LED panel). Other rooms and other lights are not covered.
- The test set is 22 frames from one video. The held-out scan has 5 lit frames.
- Scan frame 0340 is a training frame. Shown in a demo, its score (0.98) overstates the model. Use a held-out frame such as 0048 or 0367.
- `on` and `off` are not told apart: the class is `ceiling_light`. Whether it is on is the brightness check of `lights/memory.py`.
