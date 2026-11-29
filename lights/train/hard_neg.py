"""Hard negatives from the RTAB-Map phone scan (paths.scan_frames) -> data/yolo_hn, retrain, before/after.

    python lights/train/hard_neg.py write     # data/yolo_hn = data/yolo + db frames (test split copied unchanged)
    python lights/train/hard_neg.py train     # -> runs/light-yolo11n-hn/weights/best.pt
    python lights/train/hard_neg.py conf      # pick conf on val (old and new model)
    python lights/train/hard_neg.py compare   # held-out db blocks + the test video, old vs new
    add --v2 to any step for the second run (lit frames repeated)

db frames are a continuous scan, so they are split in blocks of 40 frames: even blocks (0001-0040, 0081-0120, ...)
go to training (block 0401-0440 to val), odd blocks stay held out for the before/after count.
Every db frame was checked by eye on contact sheets (<light_work>/data/sheets/db). Everything stays outside the repos (C-05).
"""
import json
import shutil

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import ROOT, path   # noqa: E402

LW = path("light_work")          # frames, labels, runs and scores of the light model: outside the repo (C-05)
D = LW / "data"
DB = path("scan_frames")
V2 = "--v2" in sys.argv   # lit frames repeated: db x8, video x2 (the first run lost the close-up panels)
OUT = D / ("yolo_hn2" if V2 else "yolo_hn")
OLD = LW / "runs" / "light-yolo11n" / "weights" / "best.pt"
NEW = LW / "runs" / ("light-yolo11n-hn2" if V2 else "light-yolo11n-hn") / "weights" / "best.pt"


def rng(a, b):
    return [f"{i:04d}" for i in range(a, b + 1)]


# the room's LED panel, lit (finalize.lit_boxes, checked on data/sheets/db/zoom_auto.jpg; 0047 by hand: only its edge)
LIT = {"0047": [[0.90, 0.0, 0.10, 0.58]], "0048": [[0.3903, 0.0, 0.6097, 0.549]], "0049": [[0.4333, 0.0, 0.3389, 0.1323]],
       "0083": [[0.0, 0.5281, 0.9097, 0.4719]], "0084": [[0.3597, 0.2438, 0.6403, 0.5333]], "0085": [[0.4694, 0.0, 0.5306, 0.2562]],
       "0339": [[0.5139, 0.0, 0.4861, 0.3562]], "0340": [[0.225, 0.3719, 0.775, 0.5542]], "0341": [[0.0, 0.0, 0.3028, 0.5]],
       "0367": [[0.6111, 0.0, 0.3889, 0.6677]], "0368": [[0.4556, 0.0, 0.5444, 0.4146]]}
# left out entirely: other lights (corridor tubes, entrance downlights, round fixtures) and bare ceilings near the panel
SKIP = set(["0046", "0081", "0082", "0342", "0343", "0344", "0369"] + rng(126, 130) + rng(152, 156) + rng(177, 192)
           + rng(212, 218) + rng(265, 269))


def block(n):
    return (int(n) - 1) // 40


def db_split(n):
    """train / val / held (held = odd block, never trained on)."""
    b = block(n)
    return "held" if b % 2 else ("val" if b == 10 else "train")


def db_names():
    return sorted(p.stem for p in DB.glob("*.jpg") if p.stem not in SKIP)


def write():
    shutil.rmtree(OUT, ignore_errors=True)
    shutil.copytree(D / "yolo" / "images", OUT / "images"); shutil.copytree(D / "yolo" / "labels", OUT / "labels",
                                                                             ignore=shutil.ignore_patterns("*.cache"))
    c = {}
    for n in db_names():
        s = db_split(n)
        if s == "held":
            continue
        shutil.copy(DB / f"{n}.jpg", OUT / "images" / s / f"db_{n}.jpg")
        (OUT / "labels" / s / f"db_{n}.txt").write_text(
            "".join(f"0 {x + w / 2:.5f} {y + h / 2:.5f} {w:.5f} {h:.5f}\n" for x, y, w, h in LIT.get(n, [])))
        k = (s, "lit" if n in LIT else "none"); c[k] = c.get(k, 0) + 1
        if V2 and s == "train" and n in LIT:
            for j in range(1, 8):
                shutil.copy(DB / f"{n}.jpg", OUT / "images" / s / f"db_{n}__copy{j}.jpg")
                shutil.copy(OUT / "labels" / s / f"db_{n}.txt", OUT / "labels" / s / f"db_{n}__copy{j}.txt")
    if V2:
        for t in (OUT / "labels" / "train").glob("v79*.txt"):
            if t.read_text().strip():
                shutil.copy(OUT / "images" / "train" / f"{t.stem}.jpg", OUT / "images" / "train" / f"{t.stem}__copy1.jpg")
                shutil.copy(t, OUT / "labels" / "train" / f"{t.stem}__copy1.txt")
    (OUT / "data.yaml").write_text(f"path: {OUT}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ceiling_light\n")
    for s in ("train", "val", "test"):
        assert sorted(p.name for p in (OUT / "images" / "test").glob("*")) == sorted(p.name for p in (D / "yolo" / "images" / "test").glob("*"))
    print("db frames added", dict(sorted(c.items())), "| images per split",
          {s: len(list((OUT / "images" / s).glob("*.jpg"))) for s in ("train", "val", "test")})


def train():
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "yolo11n.pt"))
    m.train(data=str(OUT / "data.yaml"), imgsz=640, epochs=80, patience=20, batch=8, device="mps",
            project=str(LW / "runs"), name="light-yolo11n-hn2" if V2 else "light-yolo11n-hn", exist_ok=True, seed=0, workers=2,
            degrees=10, fliplr=0.5, hsv_v=0.5, plots=False)


def predictor(path):
    from ultralytics import YOLO
    from PIL import Image
    m = YOLO(str(path))

    def pred(p):
        img = Image.open(p).convert("RGB"); W, H = img.size
        r = m.predict(img, imgsz=640, conf=0.1, device="cpu", verbose=False)[0]
        return [([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], float(s)) for (x0, y0, x1, y1), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    return pred


def iou(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-9)


def count(preds, items, conf):
    """items: [(gt boxes, cached preds)] -> lights found, extra boxes, empty frames with a box."""
    hit = tot = extra = efp = ne = 0
    for gt, p in zip(items, preds):
        boxes = [b for b, s in p if s >= conf]
        tot += len(gt); hit += sum(any(iou(g, b) > 0.5 for b in boxes) for g in gt)
        extra += sum(not any(iou(g, b) > 0.5 for g in gt) for b in boxes)
        ne += not gt; efp += bool(not gt and boxes)
    return {"lights_found": f"{hit}/{tot}", "extra_boxes": extra, "empty_frames_with_a_box": f"{efp}/{ne}"}


def split_items(split):
    """Labelled frames of data/yolo_hn split: [(image path, gt boxes xywh)]."""
    out = []
    for p in sorted((OUT / "images" / split).glob("*.jpg")):
        t = (OUT / "labels" / split / (p.stem + ".txt")).read_text().split("\n")
        gt = [[cx - w / 2, cy - h / 2, w, h] for cx, cy, w, h in (map(float, l.split()[1:]) for l in t if l.strip())]
        out.append((p, gt))
    return out


def held_items():
    return [(DB / f"{n}.jpg", LIT.get(n, [])) for n in db_names() if db_split(n) == "held"]


def conf():
    """F-style pick on val: most lights found, then fewest empty frames with a box, then fewest extra boxes."""
    items = split_items("val")
    for name, w in (("old", OLD), ("new", NEW)):
        pred = predictor(w); P = [pred(p) for p, _ in items]
        rows = []
        for c in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]:
            r = count(P, [g for _, g in items], c); rows.append((c, r)); print(name, c, r)


def compare(conf_old=0.4, conf_new=None):
    conf_new = float(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "--v2" else conf_old
    res = {}
    for name, w, c in (("old", OLD, conf_old), ("new", NEW, conf_new)):
        pred = predictor(w)
        for split, items in (("db_held", held_items()), ("test", split_items("test"))):
            P = [pred(p) for p, _ in items]
            res[f"{name}/{split}"] = {"conf": c, **count(P, [g for _, g in items], c),
                                      "boxes_total": sum(s >= c for p in P for _, s in p)}
            print(name, split, res[f"{name}/{split}"])
    json.dump(res, open(LW / "out" / ("hard_neg_compare_v2.json" if V2 else "hard_neg_compare_v1.json"), "w"), indent=1)


if __name__ == "__main__":
    {"write": write, "train": train, "conf": conf, "compare": compare}[sys.argv[1]]()
