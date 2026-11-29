"""Turn the reviewed candidates into light labels (kept outside the repos, C-05).

    python lights/train/finalize.py boxes    # lit boxes on the frames picked by review -> data/lit.json, overlay sheet
    python lights/train/finalize.py write    # data/yolo (train/val/test by burst) and data/labels.jsonl
"""
import json

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from settings import path   # noqa: E402

LW = path("light_work")          # frames, labels, runs and scores of the light model: outside the repo (C-05)
D = LW / "data"
FR = D / "frames"
LIT = [f"v7944_{i:04d}.jpg" for i in list(range(9, 15)) + [242, 243] + list(range(274, 283)) if i not in (278,)] + \
      [f"v7949_{i:04d}.jpg" for i in range(222, 233)] + [f"v7950_{i:04d}.jpg" for i in range(104, 118)]


def lit_boxes(img):
    """A lit panel: a saturated white blob, grown into the softer white around it; window glints and thin strips left out."""
    hsv = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2HSV); v, s = hsv[..., 2], hsv[..., 1]
    H, W = v.shape
    core = ((v > 240) & (s < 45)).astype(np.uint8)
    soft = ((v > 205) & (s < 60)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
    n2, lab2, st2, _ = cv2.connectedComponentsWithStats(soft)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 0.004 * W * H or w / h < 0.3 or a / (w * h) < 0.5:
            continue
        j = np.bincount(lab2[lab == i]).argmax()
        X, Y, WW, HH, A = st2[j]
        if j and WW * HH <= 1.6 * w * h:
            x, y, w, h = X, Y, WW, HH
        out.append([round(x / W, 4), round(y / H, 4), round(w / W, 4), round(h / H, 4)])
    return out


def boxes():
    lit = {n: lit_boxes(Image.open(FR / n).convert("RGB")) for n in LIT}
    json.dump(lit, open(D / "lit.json", "w"), indent=0)
    off = json.load(open(D / "off_boxes.json"))
    f = ImageFont.truetype("/System/Library/Fonts/AppleSDGothicNeo.ttc", 15)
    items = [(n, b, (0, 255, 0)) for n, bs in lit.items() for b in bs] + [(n, b, (255, 60, 60)) for n, b in off.items()]
    names = list(dict.fromkeys(n for n, _, _ in items))
    tw, th = 240, 427
    sheet = Image.new("RGB", (8 * tw, -(-len(names) // 8) * th))
    for k, n in enumerate(names):
        im = Image.open(FR / n).convert("RGB").resize((tw, th)); d = ImageDraw.Draw(im)
        for m, (x, y, w, h), c in items:
            if m == n:
                d.rectangle([x * tw, y * th, (x + w) * tw, (y + h) * th], outline=c, width=2)
        d.text((3, 3), n[1:10], font=f, fill=(255, 255, 0)); sheet.paste(im, ((k % 8) * tw, (k // 8) * th))
    sheet.save(D / "sheets" / "final.jpg", quality=82)
    print({k: len(v) for k, v in lit.items() if len(v) != 1}, "lit frames", len(lit), "off", len(off))


# frames seen on the review sheets with no light in view: window glints, power strips, the AC, switch glow
NEG = [f"v7944_{i:04d}.jpg" for i in list(range(21, 30)) + list(range(60, 66)) + [87, 172, 173, 181, 182, 185, 187, 189, 199, 207, 211]
       + list(range(215, 220)) + [221, 223, 224, 225, 226, 227, 229, 230, 232, 233, 234, 235, 236, 240, 241, 256, 257, 259, 260, 261, 269, 283, 287]] + \
      ["v7949_0028.jpg", "v7949_0204.jpg"] + [f"v7950_{i:04d}.jpg" for i in [29] + list(range(40, 47))]


def write():
    """YOLO folders by burst (a run of neighbouring frames): 7950 is the test set, val is picked by burst."""
    import shutil
    lit, off = json.load(open(D / "lit.json")), json.load(open(D / "off_boxes.json"))
    recs = {n: [{"device": "ceiling_light", "state": "on", "bbox": b} for b in bs] for n, bs in lit.items()}
    for n, b in off.items():
        recs[n] = [{"device": "ceiling_light", "state": "off", "bbox": b}]
    for n in NEG:
        assert n not in recs and (FR / n).exists(), n
        recs[n] = []
    names = sorted(recs)
    burst, b, prev = {}, 0, None
    for n in names:
        v, i = n[1:5], int(n[6:10])
        if prev is None or prev[0] != v or i - prev[1] > 3:
            b += 1
        burst[n], prev = f"v{v}-b{b:02d}", (v, i)
    # val: whole bursts picked so it holds lit, off and empty frames; too few bursts for a random pick
    val = {burst[n] for n in ("v7949_0222.jpg", "v7949_0046.jpg", "v7944_0060.jpg", "v7949_0028.jpg")}
    out = D / "yolo"
    shutil.rmtree(out, ignore_errors=True)
    with open(D / "labels.jsonl", "w") as f:
        for n in names:
            split = "test" if n.startswith("v7950") else ("val" if burst[n] in val else "train")
            for sub in ("images", "labels"):
                (out / sub / split).mkdir(parents=True, exist_ok=True)
            shutil.copy(FR / n, out / "images" / split / n)
            (out / "labels" / split / n.replace(".jpg", ".txt")).write_text(
                "".join(f"0 {x + w / 2:.5f} {y + h / 2:.5f} {w:.5f} {h:.5f}\n" for x, y, w, h in (r["bbox"] for r in recs[n])))
            f.write(json.dumps({"image": n, "video": "IMG_" + n[1:5], "t_s": (int(n[6:10]) - 1) / 2, "burst": burst[n], "split": split,
                                "lights": recs[n]}) + "\n")
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: ceiling_light\n")
    from collections import Counter
    c = Counter((json.loads(l)["split"], "on" if any(r["state"] == "on" for r in json.loads(l)["lights"]) else
                 "off" if json.loads(l)["lights"] else "none") for l in open(D / "labels.jsonl"))
    print(dict(sorted(c.items())))


if __name__ == "__main__":
    {"boxes": boxes, "write": write}[sys.argv[1]]()
