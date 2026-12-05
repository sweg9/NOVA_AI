# ai-engine

Recognition and checking for NOVA: the `ai_engine` package the Nitro Enclave runs, and the scripts that train and score its models offline. All parts of the system are also gathered by where they run in [NOVA](https://github.com/sweg9/NOVA): `training/`.

## Project Structure

```text
ai-engine/
├── ai_engine/          # the Engine the enclave calls (pip install .); FakeEngine for the enclave's tests
├── detector/           # FR-01: YOLO11n control detector: build the set, train, final test
├── state/              # switch on/off classifier (YOLO11n-cls)
├── linker/             # FR-02: which device a control runs (prior.json), and a run simulator
├── effect_check/       # FR-08: before-and-after check (brightness measure, learned MobileNet)
├── lights/             # the demo room's ceiling-light detector, trained with hard negatives
├── synthetic/          # Blender renders of switch panels for training
├── demo/               # camera demo in the browser and a recorded room walk
├── reports/            # model cards and scores
├── tests/              # FR-01, FR-02 and Engine tests, no model files or home photos needed
├── settings.yaml       # every number and path (C-12); settings.py loads it for the scripts
└── skills/             # harness, as a git submodule
```

Weights go in `models/` and are git-ignored; the trained ones are on the `models-lfs` branch. The photos are in the private [dataset](https://github.com/sweg9/dataset) repository, checked out next to this one.

## Interface for the enclave

The enclave program in `backend-server` (`src/backend/enclave/`) imports this package and calls it through one `ai_engine.Engine` object. The hub and the server never import it. The enclave gets its settings over vsock at start, so no image holds them. The calls, their results and the settings they need are on the wiki: [ai-engine interface](https://sweg9.github.io/docs/api/ai-engine).

```python
import yaml
from ai_engine import Engine

engine = Engine.load(yaml.safe_load(settings_text))   # the enclave gets settings_text over vsock
controls = engine.detect_controls(frame)              # frame: uint8 BGR array
guesses = engine.link_guess(controls, "living_room")
```

| Call | Now |
|---|---|
| `detect_controls`, `link_guess`, `is_clear`, `measure_change`, `find_people`, `plan_press` | Work. `detect_controls` and `find_people` need their weights in `models/` (git-ignored) and raise `EngineError` without them, so a missing model never reads as "nothing there" |
| `check_effect` | The brightness measure for `light` (lamp area, then the whole frame as the second check). `fan` answers `unsure` until `check.fan` thresholds are measured. With `check.learned: true` the learned MobileNet check (`paths.effect_weights`) is the main check of a light |
| `detect_devices` | The demo room's ceiling-light detector (`models/light-yolo11n-hn2.pt` from the `models-lfs` branch), its class `ceiling_light` named `light` through `devices.types` |
| `read_state` | YOLO11n-cls for wall switches (`models/state-yolo11n-cls.pt`, trained by `state/train.py`). Other kinds stay `unknown` |
| `refind_control` | By kind and place: the same kind whose center moved at most `refind.max_shift`. There are no picture fingerprints (DINOv2 was dropped on 2026-12-03) |

`ai_engine.testing.FakeEngine` answers from a script for the enclave program's tests. The package installs alone with `pip install .` (add `[models]` for YOLO); `python -m pytest` runs its tests without model files.

## Skills and standards

`skills/` is a git submodule of [harness](https://github.com/sweg9/harness). It holds the shared standards and skills for this project. Claude Code finds the skills through `.claude/skills`.

```bash
git clone --recurse-submodules <this repo>
git submodule update --init            # in a repo that is already cloned
git submodule update --remote skills   # move to the latest skills, then commit
```

## Models

Control detector (YOLO11n), light detector, link guess and before/after effect check, with a camera demo (FR-01, FR-02).

| Model | Card |
|---|---|
| control detector, in use (`paths.detector_weights`) | [reports/yolo11n-640-touch2x.md](reports/yolo11n-640-touch2x.md) |
| control detector, previous | [reports/yolo11n-640-synth.md](reports/yolo11n-640-synth.md) |
| ceiling-light detector | [reports/light-yolo11n-hn2.md](reports/light-yolo11n-hn2.md) |

```bash
pip install -r requirements.txt                 # Python 3.11
python detector/build_yolo.py                   # needs ../dataset and ../synthetic/evidence; renders ../synthetic/demo
python detector/train.py
python linker/linker.py --fit --eval
python effect_check/learned.py --train --eval
python linker/sim.py --checker learned --only syn-e41 syn-e42
python demo/server.py                           # http://localhost:8000, camera in Chrome
python -m pytest tests                          # FR-01 and FR-02 tests, no home photos
python detector/eval_test.py NAME WEIGHTS       # final test score of a chosen model (once)
python demo/video_run.py VIDEO.MOV OUT_DIR      # a recorded room walk through the demo pipeline
```

Light detector (`lights/train/`). Frames and labels stay outside the repo in `paths.light_work` (C-05):

```bash
python lights/train/label_frames.py extract VIDEO...
python lights/train/finalize.py boxes && python lights/train/finalize.py write
python lights/train/train_light.py train
python lights/train/hard_neg.py write --v2 && python lights/train/hard_neg.py train --v2
python lights/train/hard_neg.py compare 0.4 --v2
```

Settings are in `settings.yaml` (C-12). Weights go in `models/` and are git-ignored.
Synthetic renders: `synthetic/run_par.sh` with Blender 5.2.

### Demo bedroom set (rendered on your machine)

Synthetic photos of the demo room: every scene is a bedroom, every key runs a ceiling light
(`bedroom_ceiling_light`, `bedroom_ceiling_light_2`), most plates are flat touch panels whose
indicator is lit while the light is off, and many shots are close-ups. Seeds 61-70, about 300 photos.

The images are not in git (C-05). `python detector/build_yolo.py` renders any missing seed
folder into `../synthetic/demo` before it builds, so you only need Blender 4.5 or later:

```bash
export BLENDER=/path/to/blender                # or set synthetic.blender in settings.yaml
python synthetic/render.py                     # optional: render the set on its own (about 30 min)
python detector/build_yolo.py --no-render      # build without the demo set
```

The same seeds give the same scenes and labels on every machine. Seeds, scene count and flags
are under `synthetic` in `settings.yaml`.
