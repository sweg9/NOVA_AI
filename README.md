# ai-engine

## Interface for the enclave

The enclave program in `backend-server` (`src/backend/enclave/`) imports this package and calls it through one `ai_engine.Engine` object. The hub and the server never import it. The enclave gets its settings over vsock at start, so no image holds them. The calls, their results and the settings they need are on the wiki: [ai-engine interface](https://sweg9.github.io/docs/api/ai-engine). It is not built yet.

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
python detector/build_yolo.py                   # needs ../dataset and ../synthetic/evidence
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

Settings are in `settings.yaml` (C-12). Weights go in `models/`. The trained ones are in Git LFS (`git lfs pull` after cloning); base weights from Ultralytics are git-ignored and download on first use.
Synthetic renders: `synthetic/run_par.sh` with Blender 5.2.
