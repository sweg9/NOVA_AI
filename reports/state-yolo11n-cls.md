# state-yolo11n-cls: on/off state classifier of a wall switch

Model card (A-05) for M-S1b. Date: 2026-12-03. Requirement: FR-01 (read the state of each control), used by the
watch (FR-04 uses) and by the scan's flip detection (FR-02).

| Job | Code | Model | Weights (git-ignored) |
|---|---|---|---|
| on or off for one switch key | `state/train.py` | YOLO11n-cls from ImageNet weights, 128 px, 2 classes `off` `on`, best epoch 2 of 17 (early stop) | `models/state-yolo11n-cls.pt` |

## 1. Data

Every switch in the private dataset whose label has a `state` of on or off: the team's own photos in
`internal/ajm-touch` (the dormitory's NX touch panels), `internal/hjw` and `internal/lgh`. Each crop is the
key's box grown by `state.margin` (0.25) on each side, as the enclave crops a detected control. Crops and runs
stay in `paths.state_work` (C-05).

Split by shooting session, so no session is in two splits.

| Split | Sessions | off | on |
|---|---|---|---|
| train | ajm-touch s01, s02, s03, s06, s07; hjw s07, s08 | 52 | 49 |
| val (chooses the epoch) | ajm-touch s04 | 12 | 12 |
| test (scored once) | ajm-touch s05; lgh s06, s07 | 21 | 21 |

## 2. Results on test (42 keys)

| | Predicted off | Predicted on |
|---|---|---|
| **off** | 20 | 1 |
| **on** | 1 | 20 |

- Accuracy 40/42 (0.952): ajm-touch 27/28, lgh 13/14.
- At the Engine's `state.threshold` (0.7), 41 of 42 answers are sure; the one below it (lgh-0007, 0.60) is
  reported as `unknown`, so the Engine is wrong on 1 of 42 and unsure on 1.
- About 14 ms per crop on a laptop CPU (Intel Core Ultra 5 226V).

## 3. Limits

- 167 labelled keys in all, most of them one kind of touch panel. Rocker switches from other homes are few
  (the lgh test keys), so a new home's switches should be labelled and added before relying on it there.
- Validation reached 1.0 at epoch 2; with 24 val keys that number cannot rank epochs finely.
- Toggles and power strips have no state labels, so the class is only used for `switch`.
