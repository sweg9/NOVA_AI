"""Light labels from the dorm videos: pick frames, drop private ones, propose light boxes.

    python lights/train/label_frames.py extract VIDEO...   # frames at 2 fps -> <light_work>/data/frames, candidates -> data/cand.jsonl
    python lights/train/label_frames.py sheets             # overlay sheets of the candidates -> data/sheets/

VIDEO is a phone recording such as IMG_7944.MOV; its frames are named v7944_NNNN.jpg.

Kept outside every repo: the frames show a home (C-05). Frames with a person or a screen are left out.
Boxes are proposals: a lit panel is a bright, filled, near-rectangular blob; YOLO-World boxes are added as hints.
"""
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import ROOT, path   # noqa: E402

LW = path("light_work")          # frames, labels, runs and scores of the light model: outside the repo (C-05)
D = LW / "data"
FR = D / "frames"
FPS, LONG = 2, 1280
PRIVATE = {"person", "laptop", "tv", "cell phone", "book"}   # COCO classes that make a frame private


def extract(videos):
    from ultralytics import YOLO
    FR.mkdir(parents=True, exist_ok=True)
    coco = YOLO(str(ROOT / "yolo11n.pt"))
    world = YOLO(str(path("light_weights")))
    wnames = list(world.names.values())
    out = open(D / "cand.jsonl", "w")
    for src in videos:
        src = Path(src).expanduser(); vid = src.stem.split("_")[-1]
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vf", f"fps={FPS},scale=-2:{LONG}", "-q:v", "3",
                        "-map_metadata", "-1", str(FR / f"v{vid}_%04d.jpg")], check=True)
        for f in sorted(FR.glob(f"v{vid}_*.jpg")):
            img = Image.open(f).convert("RGB")
            r = coco.predict(img, imgsz=640, conf=0.3, device="cpu", verbose=False)[0]
            priv = sorted({r.names[int(c)] for c in r.boxes.cls.tolist()} & PRIVATE)
            if priv:
                out.write(json.dumps({"file": f.name, "private": priv}) + "\n")
                continue
            W, H = img.size
            hsv = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2HSV)
            v, s = hsv[..., 2], hsv[..., 1]
            mask = ((v > 245) & (s < 40)).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            n, lab, st, _ = cv2.connectedComponentsWithStats(mask)
            blobs = []
            for i in range(1, n):
                x, y, w, h, a = st[i]
                if a < 0.0015 * W * H or a / (w * h) < 0.55:
                    continue
                blobs.append({"box": [round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)], "fill": round(a / (w * h), 2)})
            g = world.predict(img, imgsz=640, conf=0.15, device="cpu", verbose=False)[0]
            hints = [{"name": wnames[int(c)], "conf": round(float(sc), 2), "box": [round(x0 / W, 4), round(y0 / H, 4), round((x1 - x0) / W, 4), round((y1 - y0) / H, 4)]}
                     for (x0, y0, x1, y1), c, sc in zip(g.boxes.xyxy.tolist(), g.boxes.cls.tolist(), g.boxes.conf.tolist())]
            out.write(json.dumps({"file": f.name, "private": [], "bright": blobs, "world": hints,
                                  "median": round(float(np.median(v)) / 255, 3)}) + "\n")
            out.flush()
        print(vid, "done", flush=True)


def sheets(cols=6, tile=300):
    rows = [json.loads(l) for l in open(D / "cand.jsonl")]
    keep = [r for r in rows if not r["private"] and (r["bright"] or any(h["conf"] >= 0.25 for h in r["world"]))]
    (D / "sheets").mkdir(exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 16)
    per = cols * 3
    for k in range(0, len(keep), per):
        part = keep[k:k + per]
        th = int(tile * 16 / 9)
        sheet = Image.new("RGB", (cols * tile, -(-len(part) // cols) * th), (25, 25, 25))
        for i, r in enumerate(part):
            im = Image.open(FR / r["file"]).convert("RGB").resize((tile, th))
            d = ImageDraw.Draw(im)
            for b in r["bright"]:
                x, y, w, h = b["box"]; d.rectangle([x * tile, y * th, (x + w) * tile, (y + h) * th], outline=(0, 255, 0), width=3)
            for h in r["world"]:
                if h["conf"] >= 0.25:
                    x, y, w, hh = h["box"]; d.rectangle([x * tile, y * th, (x + w) * tile, (y + hh) * th], outline=(255, 140, 0), width=2)
            d.rectangle([0, 0, tile, 22], fill=(0, 0, 0)); d.text((4, 2), f"{k + i}: {r['file']}", font=font, fill=(255, 255, 255))
            sheet.paste(im, ((i % cols) * tile, (i // cols) * th))
        sheet.save(D / "sheets" / f"s{k // per:02d}.jpg", quality=80)
    print(len(rows), "frames,", sum(bool(r["private"]) for r in rows), "private,", len(keep), "with a candidate,", -(-len(keep) // per), "sheets")


if __name__ == "__main__":
    if sys.argv[1] == "extract":
        extract(sys.argv[2:])
    else:
        sheets()
