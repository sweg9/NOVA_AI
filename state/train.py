"""M-S1b: the on/off state classifier of a wall switch (FR-01), a YOLO11n-cls on the key crop.

    python state/train.py            # crops, split, train, score on test; prints the numbers for the model card

Data: every switch in the private dataset (`paths.dataset_root`) whose label has a `state` of on or off
(the team's own photos: ajm-touch, hjw, lgh). Each crop is the key's box grown by `state.margin` on each
side, as the enclave crops a detected control. Crops and runs stay in `paths.state_work` (git-ignored, C-05).

Split by shooting session, so no session is in two splits: `state.test_sessions` for the test score,
`state.val_sessions` to choose the epoch, the rest to train. The weights go to `paths.state_weights`.
"""

import json
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import S, path  # noqa: E402

C = S["state"]
SOURCES = C["sources"]


def crops(out: Path) -> Counter:
    """Writes out/<split>/<on|off>/<image>_<n>.jpg and returns how many went where."""
    shutil.rmtree(out, ignore_errors=True)
    n = Counter()
    for src in SOURCES:
        folder = path("dataset_root") / "internal" / src
        for line in (folder / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            split = "test" if r["session"] in C["test_sessions"] else "val" if r["session"] in C["val_sessions"] else "train"
            im = None
            for i, k in enumerate(r["controls"]):
                if k.get("kind") != "switch" or k.get("state") not in ("on", "off") or not k.get("bbox"):
                    continue
                if im is None:
                    im = Image.open(folder / "images" / f"{r['image_id']}.jpg").convert("RGB")
                W, H = im.size
                x, y, w, h = k["bbox"]
                m = C["margin"]
                box = (max(0, (x - w * m) * W), max(0, (y - h * m) * H),
                       min(W, (x + w * (1 + m)) * W), min(H, (y + h * (1 + m)) * H))
                d = out / split / k["state"]
                d.mkdir(parents=True, exist_ok=True)
                im.crop(box).save(d / f"{r['image_id']}_{i}.jpg", quality=95)
                n[(split, k["state"])] += 1
    return n


def train(data: Path):
    from ultralytics import YOLO

    t = C["train"]
    model = YOLO(t["model"])
    model.train(data=str(data), epochs=t["epochs"], imgsz=t["imgsz"], batch=t["batch"], patience=t["patience"],
                device=t["device"], workers=0, project=str(path("state_work") / "runs"), name="state", exist_ok=True,
                seed=0, deterministic=True, plots=False, verbose=False)
    return Path(model.trainer.best)


def score(weights: Path, data: Path):
    """Accuracy on test, and the share the Engine would leave unknown under `state.threshold`."""
    from ultralytics import YOLO

    m = YOLO(str(weights))
    right = sure = total = 0
    for f in sorted((data / "test").glob("*/*.jpg")):
        r = m.predict(str(f), imgsz=C["train"]["imgsz"], verbose=False)[0]
        name, conf = r.names[int(r.probs.top1)], float(r.probs.top1conf)
        total += 1
        right += name == f.parent.name
        if conf >= S["state"]["threshold"]:
            sure += 1
    return right, sure, total


if __name__ == "__main__":
    data = path("state_work") / "crops"
    counts = crops(data)
    print("crops:", dict(sorted(counts.items())))
    best = train(data)
    out = path("state_weights")
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(best, out)
    right, sure, total = score(out, data)
    print(f"test: {right}/{total} right ({right / total:.3f}); {sure}/{total} at or above threshold {S['state']['threshold']}")
