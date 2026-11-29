"""Find lights in a frame and link switch keys to them.

The finder is a stand-in (YOLO-World with fixed prompts) until real light photos are labelled.
It mistakes small wall plates for wall lights, so boxes that cover a detected control are dropped.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import S, path   # noqa: E402

L = S["lights"]
PROMPT_DEVICE = list(L["prompts"].values())


def overlap(a, b):
    """Share of box a covered by box b; boxes are [x, y, w, h] ratios."""
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / max(a[2] * a[3], 1e-9)


class LightFinder:
    def __init__(self, weights=None):
        from ultralytics import YOLO
        w = Path(weights or path("light_weights"))
        self.model = YOLO(str(w)) if w.exists() else None

    def find(self, img, controls, device="cpu"):
        if self.model is None:
            return []
        r = self.model.predict(img, imgsz=640, conf=L["conf"], device=device, verbose=False)[0]
        W, H = img.size
        out = []
        for (x0, y0, x1, y1), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            box = [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]
            if box[2] * box[3] < L["min_area"]:
                continue
            if any(overlap(c2["box"], box) > L["max_control_overlap"] or overlap(box, c2["box"]) > 0.5 for c2 in controls):
                continue
            cx, cy, k = box[0] + box[2] / 2, box[1] + box[3] / 2, L["near_control"]
            if any(c2["box"][0] - k * c2["box"][2] < cx < c2["box"][0] + (1 + k) * c2["box"][2] and
                   c2["box"][1] - k * c2["box"][3] < cy < c2["box"][1] + (1 + k) * c2["box"][3] for c2 in controls):
                continue
            dev = PROMPT_DEVICE[int(c)]
            if dev == "floor_lamp" and box[1] + box[3] < 0.3:     # a "lamp" hanging at the top is a ceiling light
                dev = "ceiling_light"
            elif dev == "floor_lamp" and box[1] + box[3] < 0.6:   # one that ends high on the wall is a wall light
                dev = "wall_light"
            out.append({"kind": "light", "device": dev, "conf": round(float(s), 2), "box": box})
        # one box per light: drop boxes mostly inside a stronger one
        out.sort(key=lambda b: -b["conf"])
        keep = []
        for b in out:
            if not any(overlap(b["box"], k["box"]) > 0.6 for k in keep):
                keep.append(b)
        for i, b in enumerate(keep):
            b["id"] = i
        return keep


NOT_LIGHT = {"exhaust_fan", "other"}


def link_p(p, device):
    """Chance that a key runs a light of this kind. The finder's kind is often wrong (a wall light
    called a lamp), so part of the chance of any light counts too."""
    any_light = sum(v for d, v in p.items() if d not in NOT_LIGHT)
    return L["kind_trust"] * p.get(device, 0.0) + (1 - L["kind_trust"]) * any_light


def link(keys, lights, probs, fixed=None):
    """Link each switch key to a light in view, or to the class it most likely runs out of view.

    keys: boxes with kind == "switch"; probs[i]: P(device class) of keys[i] from the linker.
    A light goes to at most one key; the pair with the highest P(class of the light) x conf goes first.
    fixed: {key index: light id or None} for links a press has verified; they go first and stay.
    """
    byid = {l["id"]: l for l in lights}
    fixed = fixed or {}
    p_link = [{l["id"]: link_p(probs[i], l["device"]) for l in lights} for i in range(len(keys))]
    pairs = sorted(((p_link[i][l["id"]] * l["conf"], i, l["id"])
                    for i in range(len(keys)) for l in lights
                    if p_link[i][l["id"]] >= L["min_link_p"]), reverse=True)
    used_k, used_l = set(), set()
    for i, j in fixed.items():
        used_k.add(i)
        if j is None:
            keys[i]["link"] = {"light": None, "device": "other", "p": L["verified_p"], "verified": True, "unseen": True}
        else:
            used_l.add(j)
            dev = byid[j]["device"] if j in byid else "ceiling_light"
            keys[i]["link"] = {"light": j, "device": dev, "p": L["verified_p"], "verified": True}
    for score, i, j in pairs:
        if i in used_k or j in used_l:
            continue
        used_k.add(i); used_l.add(j)
        keys[i]["link"] = {"light": j, "device": byid[j]["device"], "p": round(p_link[i][j], 2)}
    _fallback(keys, probs, used_k)
    for k in keys:
        k["link"]["check"] = not k["link"].get("verified") and k["link"]["p"] < L["verify_below"]
    return keys


def _fallback(keys, probs, used_k):
    for i, k in enumerate(keys):
        if i not in used_k:
            dev, p = max(probs[i].items(), key=lambda kv: kv[1]) if probs[i] else ("other", 0.0)
            k["link"] = {"light": None, "device": dev, "p": round(p, 2)}
