"""Score detector weights once on the test split (the team eval split), as in the model cards.

    python detector/eval_test.py NAME WEIGHTS [--device mps]   -> reports/test_scores.json[NAME]

Ultralytics val on data/yolo (detector/build_yolo.py), conf 0.001, IoU 0.7, 640 px.
The test split is for the final score of a chosen model only, never for model choice.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import ROOT, path   # noqa: E402
from ultralytics import YOLO   # noqa: E402

OUT = ROOT / "reports" / "test_scores.json"


def r3(v):
    return round(float(v), 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("weights")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    data = path("build_dir")
    with tempfile.TemporaryDirectory() as tmp:
        m = YOLO(a.weights).val(data=str(data / "data.yaml"), split="test", imgsz=640, conf=0.001, iou=0.7, batch=16,
                                device=a.device, plots=False, verbose=False, project=tmp, name=a.name, exist_ok=True)
    res = {"weights": Path(a.weights).name, "speed_ms": {k: r3(v) for k, v in m.speed.items()},
           "all": dict(zip(("precision", "recall", "map50", "map50_95"), map(r3, m.box.mean_results())))}
    for i, c in enumerate(m.box.ap_class_index):
        p, r, a50, a95 = m.box.class_result(i)
        res[m.names[int(c)]] = {"precision": r3(p), "recall": r3(r), "map50": r3(a50), "map50_95": r3(a95)}
    labels = list((data / "labels" / "test").glob("*.txt"))
    res["images"] = len(list((data / "images" / "test").glob("*")))
    res["boxes"] = sum(1 for f in labels for line in f.read_text().splitlines() if line.strip())
    allr = json.loads(OUT.read_text()) if OUT.exists() else {}
    allr[a.name] = res
    OUT.write_text(json.dumps(allr, indent=1) + "\n")
    print(a.name, json.dumps(res))
