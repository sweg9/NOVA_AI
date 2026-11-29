"""Remember the lights seen while the camera moves around a room.

A switch and the light it runs are rarely in one frame, but a video of the room shows both.
Each sighting of a light is matched to a remembered light:
- with the phone's direction (compass yaw and pitch from the page), by the direction of the light;
- without it, by overlap with the box where the light was last seen (the camera came back to it).
"""
import base64
import io
import time

import numpy as np

from finder import L

M = L["memory"]
ST = L["state"]


def lit(gray, box):
    """True when the light in box is on: its brightest 10% stand out from the frame."""
    H, W = gray.shape
    x, y, w, h = box
    crop = gray[int(y * H):max(int((y + h) * H), int(y * H) + 1), int(x * W):max(int((x + w) * W), int(x * W) + 1)]
    if crop.size == 0:
        return None
    top = np.percentile(crop, 90)
    return bool(top / max(np.median(gray), 0.04) > ST["on_ratio"] and top > 0.6)


def iou(a, b):
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)


def ang(a, b):
    dy = (a[0] - b[0] + 180) % 360 - 180
    return (dy ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def signature(gray):
    """Edges of a small grey frame: the layout of the view, little changed by a light going on or off."""
    g = np.log(gray[::4, ::4] + 0.02)      # log: a light going on scales brightness, edges keep their place
    e = np.abs(np.diff(g, axis=0))[:, :-1] + np.abs(np.diff(g, axis=1))[:-1, :]
    e = e - e.mean()
    return e / (np.linalg.norm(e) + 1e-6)


def thumb(img, box, size=72):
    W, H = img.size
    x, y, w, h = box
    pad = 0.25
    crop = img.crop((int(max(0, x - w * pad) * W), int(max(0, y - h * pad) * H),
                     int(min(1, x + w * (1 + pad)) * W), int(min(1, y + h * (1 + pad)) * H)))
    crop.thumbnail((size, size))
    buf = io.BytesIO(); crop.save(buf, "JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


class RoomMemory:
    def __init__(self):
        self.lights, self.frame, self.next_id, self.touched = [], 0, 0, time.time()
        self.bright = None         # median brightness of the last frame
        self.press = None          # the press being checked: key, frame, light states before it
        self.verified = {}         # key id -> light id, or None for "no light changed"

    def update(self, found, img, view=None):
        """found: lights of this frame (finder.find). view: (yaw, pitch, hfov, vfov) in degrees, or None."""
        self.frame += 1; self.touched = time.time()
        gray = np.asarray(img.convert("L").resize((160, 120)), dtype=np.float32) / 255
        sig = signature(gray)
        self.bright = float(np.median(gray))
        for m in self.lights:
            m["box"] = None
        for f in found:
            cx, cy = f["box"][0] + f["box"][2] / 2, f["box"][1] + f["box"][3] / 2
            d = (view[0] - (cx - 0.5) * view[2], view[1] - (cy - 0.5) * view[3]) if view else None
            best = None
            for m in self.lights:
                if m["box"] is not None:
                    continue
                if d and m["dir"]:
                    near = ang(d, m["dir"]) < M["same_deg"]
                else:
                    near = iou(f["box"], m["last_box"]) > M["same_iou"]   # back to where it was last seen
                if near and (best is None or m["conf"] > best["conf"]):
                    best = m
            if best is None:
                if len(self.lights) >= M["max_lights"]:
                    continue
                best = {"id": self.next_id, "hits": 0, "conf": 0.0, "dir": None, "device": f["device"]}
                self.next_id += 1
                self.lights.append(best)
            best["hits"] += 1
            best["box"] = best["last_box"] = f["box"]
            best["last_frame"] = self.frame
            if d:
                best["dir"] = d if best["dir"] is None else (d[0] * 0.3 + best["dir"][0] * 0.7, d[1] * 0.3 + best["dir"][1] * 0.7)
            if f["conf"] >= best["conf"]:
                best.update(conf=f["conf"], device=f["device"], thumb=thumb(img, f["box"]))
            best["on"] = lit(gray, f["box"])
            best["sig"], best["est"] = sig, False
        # a light off is often not found again: measure it where it should be when the camera is back there
        for m in self.lights:
            if m["box"] is not None or "last_box" not in m:
                continue
            box = None
            if view and m["dir"]:
                cx = 0.5 - ((m["dir"][0] - view[0] + 180) % 360 - 180) / view[2]
                cy = 0.5 - (m["dir"][1] - view[1]) / view[3]
                w, h = m["last_box"][2], m["last_box"][3]
                if 0.05 < cx < 0.95 and 0.05 < cy < 0.95:
                    box = [cx - w / 2, cy - h / 2, w, h]
            elif not view and "sig" in m and float((sig * m["sig"]).sum()) > M["same_view"]:
                box = m["last_box"]
            if box:
                m["box"], m["est"], m["on"] = box, True, lit(gray, box)
        self.check_press()
        return self.known()

    # --- a press to verify a weak link: the key is pressed, then the lights are shown again ---
    def start_press(self, key):
        self.press = {"key": key, "frame": self.frame, "status": "waiting",
                      "before": {m["id"]: m.get("on") for m in self.known() if m.get("on") is not None},
                      "ids": {m["id"] for m in self.lights}, "bright": self.bright, "seen": {}}

    def end_press(self, light=None):
        """Called when the user says nothing changed (light None)."""
        if self.press:
            self.verified[self.press["key"]] = light
            self.press["status"] = "none"

    def check_press(self):
        p = self.press
        if not p or p["status"] != "waiting":
            return
        for m in self.lights:
            if m["box"] is None or m["id"] not in p["before"] or m.get("on") is None:
                continue
            if m["on"] != p["before"][m["id"]]:
                p["seen"][m["id"]] = p["seen"].get(m["id"], 0) + 1
            else:
                p["seen"][m["id"]] = 0
            if p["seen"][m["id"]] >= ST["change_frames"]:
                p.update(status="found", light=m["id"], change="off_to_on" if m["on"] else "on_to_off")
                self.verified[p["key"]] = m["id"]
                return
        # a light that was off in a dark room is not found before the press: one that shows up lit
        # after it, while the whole picture got much brighter, is the light the key turned on
        if p["bright"] is None or self.bright is None:
            return
        for m in self.known():
            if m["id"] in p["ids"] or m["box"] is None or m.get("est") or not m.get("on"):
                continue
            if self.bright > ST["new_light_jump"] * max(p["bright"], 0.02):
                p.update(status="found", light=m["id"], change="off_to_on", new=True)
                self.verified[p["key"]] = m["id"]
                return

    def press_state(self):
        if not self.press:
            return None
        p = self.press
        return {"key": p["key"], "status": p["status"], "light": p.get("light"), "change": p.get("change"),
                "compared": sorted(p["before"])}

    def known(self):
        return [m for m in self.lights if m["hits"] >= M["min_hits"]]

    def public(self):
        return [{"id": m["id"], "device": m["device"], "conf": m["conf"], "hits": m["hits"], "box": m["box"], "est": m.get("est", False), "on": m.get("on"),
                 "dir": [round(v, 1) for v in m["dir"]] if m["dir"] else None, "thumb": m.get("thumb")}
                for m in self.known()]
