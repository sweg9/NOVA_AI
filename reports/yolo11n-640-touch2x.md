# yolo11n-640-touch2x: control detector with the dorm touch panels

Model card (A-05) for the control detector on this branch. Date: 2026-11-29.
Requirement: FR-01 (find controls). The link guess and the effect check are unchanged: see `reports/yolo11n-640-synth.md`.

| Job | File | Model | Weights (git-ignored) |
|---|---|---|---|
| find controls (FR-01) | `detector/` | YOLO11n, 640 px, best epoch 50 of 56 | `models/detector-yolo11n-640-touch2x.pt` |

Machine-readable numbers for benchmarking: `reports/yolo11n-640-touch2x.json`.

## 1. Why this run

The previous detector (`yolo11n-640-synth`) did not find the NX touch panels of the dormitory rooms. On the 13 test photos of those panels its switch mAP50 is 0.007. This run adds the team folder `ajm-touch` and fixes the protocol fault of the previous card: model choice no longer sees the team `eval` split.

## 2. Training data

- **Team dataset at `7b4e9d7`.**
  - This is the first commit with `ajm-touch`: 60 photos of NX touch panels, each panel labelled as two keys with their state.
  - All folders except `roboflow-switch-3inct`, which boxes the whole plate, not the key.
- **Oversampling.** Each `ajm-touch` training photo is used twice (`detector.oversample` in `settings.yaml`).
- **Synthetic renders.** `synthetic/synth_evidence.py`, seeds 21–40, as before: one photo per scene plus one crop zoomed on the plate.
- **Classes.** Those of `data-model.md`: `switch`, `toggle`, `power_strip`.
- **Correction to the previous card.** `reports/yolo11n-640-synth.md` gives the data commit as `1111830`. That commit is older than the move of the labels to the three kinds (`110af6b`). The right commit for that model is `74d5a12`.

| Split | Images | Boxes |
|---|---|---|
| train: team `revise` (other folders) | 1940 | 3836 |
| train: `ajm-touch` (44 photos × 2) | 88 | 200 |
| train: synthetic scenes | 837 | 2166 |
| train: synthetic crops | 837 | 2166 |
| val: whole `revise` bursts, 10% by hash of the burst id | 226 | 465 |
| test: team `eval` | 582 | 1279 |

**Protocol.**
- `val` chose `best.pt`, and `detector/stop_on_plateau.py` watched it (`detector.train.plateau`).
- `test` is the team `eval` split. It was scored once per model, after training.
- Val numbers are therefore not comparable with the 0.811 mAP50 of the previous card, which was measured on `eval` while `eval` was its val set.

## 3. Results on the test split (team `eval`)

582 images, 1279 boxes. Settings: conf 0.001, IoU 0.7, Ultralytics val. Both models were run on this same set with the same settings.

| Class | Old: synth (P / R / mAP50 / mAP50-95) | New: touch2x (P / R / mAP50 / mAP50-95) |
|---|---|---|
| all | 0.865 / 0.740 / 0.796 / 0.539 | 0.837 / 0.760 / **0.809** / 0.536 |
| switch | 0.869 / 0.666 / 0.743 / 0.469 | 0.879 / 0.704 / **0.792 / 0.504** |
| toggle | 0.869 / 0.724 / 0.798 / 0.545 | 0.838 / 0.735 / 0.802 / 0.527 |
| power_strip | 0.856 / 0.831 / **0.845 / 0.602** | 0.796 / 0.841 / 0.835 / 0.577 |
| `ajm-touch` only (13 images, 30 switch boxes) | 0.045 / 0.067 / 0.007 / 0.002 | 0.776 / 0.767 / **0.798 / 0.336** |

Val score (0.1·mAP50 + 0.9·mAP50-95) on the test split: old 0.565, new 0.563.

**Reading.**
- Switches are better overall: +0.049 mAP50, +0.035 mAP50-95.
- The dormitory touch panels go from not found to mostly found. The set is small: 13 photos.
- Power strips are a little worse: −0.025 mAP50-95, and precision drops from 0.856 to 0.796.
- Toggles barely change.
- The `ajm-touch` row is a subset of the same test run, not a second look at test for model choice.

## 4. Training run

- Apple M2 Pro GPU (`mps`), about 3.5 min per epoch. Inference takes 1.9 ms per image.
- 60 epochs were planned, with the plateau rule of `settings.yaml`.
- The run was stopped by hand during epoch 57. Val had not beaten the epoch-50 best (0.574) for 6 epochs.
- `best.pt` is epoch 50. Its optimizer state was stripped into `models/detector-yolo11n-640-touch2x.pt`.

| Epoch | 10 | 20 | 30 | 40 | 48 | **50** | 56 |
|---|---|---|---|---|---|---|---|
| val mAP50 | 0.636 | 0.671 | 0.733 | 0.781 | 0.784 | **0.805** | 0.795 |
| val mAP50-95 | 0.350 | 0.407 | 0.452 | 0.507 | 0.533 | **0.548** | 0.546 |

## 5. Regression check (`model-regression`, M-S1a)

| Measure on test | Old | New | Verdict |
|---|---|---|---|
| switch recall | 0.666 | 0.704 | better |
| toggle recall | 0.724 | 0.735 | better |
| power_strip recall | 0.831 | 0.841 | better |
| switch precision | 0.869 | 0.879 | better |
| toggle precision | 0.869 | 0.838 | worse |
| power_strip precision | 0.856 | 0.796 | worse |

- **Verdict: needs a decision.** Recall is better for every kind, and the dormitory panels are found for the first time. Precision is lower for toggles and power strips.
- **Decision (2026-11-29, branch owner): accepted with a known precision loss.** By the `model-regression` rule alone (not worse on every measure), the verdict would be reject. It is overridden on purpose:
  - Without this model the dormitory touch panels are not found at all: switch mAP50 0.007 → 0.798 on `ajm-touch`.
  - Recall is better for every kind.
  - The cost is precision: toggles −0.031 and power strips −0.060.
- `paths.detector_weights` in `settings.yaml` now points to this model. `models/detector-yolo11n-640-synth.pt` is kept, so the switch can be undone in one line.
- Follow-up before the next detector version: count the false toggle and power-strip boxes on the dorm footage, and re-tune `detector.predict.conf`. The footage stays outside the repo (C-05).
- `detector.predict.conf` (0.3) was not re-tuned for the new model.

## Limits

- `ajm-touch` test is 13 photos, from a few rooms. The touch-panel numbers carry wide error.
- The NX panels are labelled as two keys. The one-key panels in the team's own dorm footage were looked at, not measured. The footage is kept outside the repos (C-05).
- Power-strip precision fell. Before adoption, check the false boxes on the dorm footage. The previous detector already boxes some furniture as `toggle`.
