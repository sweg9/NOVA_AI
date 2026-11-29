"""Train a ceiling-light detector on the dorm labels and compare it with the YOLO-World stand-in.

    python lights/train/train_light.py train     # yolo11n from COCO weights -> <light_work>/runs/light-yolo11n/weights/best.pt
    python lights/train/train_light.py compare   # both models on the held-out test video (IMG_7950)

Data: data/yolo (finalize.py). Everything stays outside the repos (C-05).
"""
import json

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import ROOT, path   # noqa: E402

LW = path("light_work")          # frames, labels, runs and scores of the light model: outside the repo (C-05)
D = LW / "data"
RUN = LW / "runs" / "light-yolo11n"


def train():
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "yolo11n.pt"))
    m.train(data=str(D / "yolo" / "data.yaml"), imgsz=640, epochs=80, patience=20, batch=8, device="mps",
            project=str(LW / "runs"), name="light-yolo11n", exist_ok=True, seed=0, workers=2,
            degrees=10, fliplr=0.5, hsv_v=0.5, plots=False)


def iou(a, b):
    iw = max(0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])); ih = max(0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / (a[2] * a[3] + b[2] * b[3] - iw * ih + 1e-9)


def score(pred, split="test", conf=0.25):
    """Per frame: is each labelled light found (IoU > 0.5)? How many boxes are not on a light?"""
    rows = [json.loads(l) for l in open(D / "labels.jsonl") if json.loads(l)["split"] == split]
    hit = tot = extra = empty_fp = 0
    for r in rows:
        boxes = [b for b, s in pred(D / "frames" / r["image"]) if s >= conf]
        gt = [l["bbox"] for l in r["lights"]]
        tot += len(gt); hit += sum(any(iou(g, b) > 0.5 for b in boxes) for g in gt)
        extra += sum(not any(iou(g, b) > 0.5 for g in gt) for b in boxes)
        empty_fp += bool(not gt and boxes)
    n_empty = sum(not r["lights"] for r in rows)
    return {"lights_found": f"{hit}/{tot}", "extra_boxes": extra, "empty_frames_with_a_box": f"{empty_fp}/{n_empty}"}


def compare():
    from ultralytics import YOLO
    from PIL import Image

    def wrap(m):
        def pred(p):
            img = Image.open(p).convert("RGB"); W, H = img.size
            r = m.predict(img, imgsz=640, conf=0.1, device="cpu", verbose=False)[0]
            return [([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], float(s)) for (x0, y0, x1, y1), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        return pred
    new = YOLO(str(RUN / "weights" / "best.pt"))
    old = YOLO(str(path("light_weights")))
    for split in ("val", "test"):
        print(split, "trained yolo11n:", score(wrap(new), split), "| YOLO-World (conf 0.15):", score(wrap(old), split, 0.15))
    m = new.val(data=str(D / "yolo" / "data.yaml"), split="test", imgsz=640, device="cpu", plots=False, verbose=False)
    print("test mAP50", round(m.box.map50, 3), "mAP50-95", round(m.box.map, 3))


if __name__ == "__main__":
    {"train": train, "compare": compare}[sys.argv[1]]()
