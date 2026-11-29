"""Run a recorded walk through a room through the demo pipeline and write an annotated video.

    python demo/video_run.py VIDEO.MOV OUT_DIR [--room bedroom] [--weights models/...pt]

Same steps as demo/server.py /detect, frame by frame: controls -> lights remembered across the walk ->
key-to-light links. A press is caught without a tap: the lamp on an NX key flips. The lights are then
watched for the change that verifies the link (RoomMemory.check_press).
Stretches with no control, outlet or light in view play at video.fast times speed.

The input video and the output show a home: keep both out of every repo (C-05).
Writes OUT_DIR/<name>_run.mp4 and OUT_DIR/<name>_events.jsonl.
"""
import argparse
import base64
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("out")
ap.add_argument("--room", default="bedroom")
ap.add_argument("--weights", default=None)
ap.add_argument("--max-s", type=float, default=None, help="only the first seconds (for a quick try)")
ap.add_argument("--reuse", action="store_true", help="render again from the saved analysis")
ap.add_argument("--keep", default=None, help="stretches kept at normal speed, e.g. 5-7.5,16-18.5 (seconds)")
ap.add_argument("--target-s", type=float, default=None, help="with --keep: speed the rest up so the video lasts this long")
A = ap.parse_args()

sys.argv = [sys.argv[0]] + (["--weights", A.weights] if A.weights else [])
sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as srv   # noqa: E402  (its argparse reads the argv set above; the server does not start)
from memory import RoomMemory   # noqa: E402
from settings import S, path   # noqa: E402

V = S["video"]
FONT = "/System/Library/Fonts/AppleSDGothicNeo.ttc"
COL = {"switch": (60, 220, 120), "toggle": (60, 220, 120), "power_strip": (80, 170, 255), "outlet": (200, 110, 255),
       "light": (255, 170, 40), "check": (255, 90, 90), "ok": (90, 230, 255)}


def frames(video, max_s=None):
    """Decoded frames, rotated upright and scaled so the long side is V['long_side']."""
    probe = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                       "stream=width,height:stream_side_data=rotation", "-of", "json", video],
                                      capture_output=True, text=True).stdout)["streams"][0]
    w, h = probe["width"], probe["height"]
    if any(abs(d.get("rotation", 0)) == 90 for d in probe.get("side_data_list", [])):
        w, h = h, w
    s = V["long_side"] / max(w, h)
    W, H = round(w * s / 2) * 2, round(h * s / 2) * 2
    cmd = ["ffmpeg", "-v", "quiet", "-hwaccel", "videotoolbox", "-i", video] + (["-t", str(max_s)] if max_s else []) + \
          ["-vf", f"fps={V['fps']},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    n = W * H * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield Image.frombuffer("RGB", (W, H), buf)
    finally:
        p.kill(); p.wait()


def key_lamp(gray, box, was):
    """On/off of the lamp of an NX key: its brightest pixels against the plate around it, with hysteresis."""
    Hh, Ww = gray.shape
    x, y, w, h = box
    crop = gray[int(y * Hh):int((y + h) * Hh) + 1, int(x * Ww):int((x + w) * Ww) + 1]
    ring = gray[max(0, int((y - h * 0.3) * Hh)):int((y + h * 1.3) * Hh) + 1, max(0, int((x - w * 0.3) * Ww)):int((x + w * 1.3) * Ww) + 1]
    if crop.size < 16:
        return was
    r = np.percentile(crop, 97) / max(np.median(ring), 0.04)
    if r > V["key_on"]:
        return True
    if r < V["key_off"]:
        return False
    return was


def analyse(video):
    mem, lamps, outlets, found = RoomMemory(), {}, [], []
    finder_out = srv.YOLO(str(path("outlet_weights"))) if path("outlet_weights").exists() else None
    det = srv.model()
    events, out, brights, shown = [], [], [], {}
    for i, img in enumerate(frames(video, A.max_s)):
        t = i / V["fps"]
        r = det.predict(img, imgsz=640, conf=V["control_conf"], device="cpu", verbose=False)[0]
        W, H = img.size
        boxes = [{"kind": r.names[int(c)], "label": srv.NAMES_KO.get(r.names[int(c)], r.names[int(c)]), "conf": round(float(s), 2),
                  "box": [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]}
                 for (x0, y0, x1, y1), c, s in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]
        keys, probs = srv.guess_links(boxes, A.room)
        fresh = i % V["light_every"] == 0
        if fresh:
            found = srv.FINDER.find(img, boxes, "cpu")
            if finder_out is not None:
                o = finder_out.predict(img, imgsz=640, conf=V["outlet_conf"], device="cpu", verbose=False)[0]
                outlets = [{"kind": "outlet", "label": "콘센트", "conf": round(float(s), 2), "box": [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]}
                           for (x0, y0, x1, y1), s in zip(o.boxes.xyxy.tolist(), o.boxes.conf.tolist())
                           if not any(_cover(b["box"], [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]) for b in boxes)]
            mem.update(found, img, None)
        # a press: the lamp of a key flips and holds
        gray = np.asarray(img.convert("L"), dtype=np.float32) / 255
        brights.append(float(np.median(gray)))
        back = brights[max(0, len(brights) - 1 - V["fps"])]
        flat = max(brights[-1], 0.02) / max(back, 0.02)
        steady = 1 / V["key_flat"] < flat < V["key_flat"]
        p0 = mem.press
        if p0 and p0["status"] == "waiting" and t - p0["t"] > V["press_window_s"]:
            p0["status"] = "timeout"
            events.append({"t": round(t, 2), "event": "timeout", "key": p0["key"]})
        ids = [f"{A.room}:{k['gang_index']}/{k['gang_count']}" for k in keys]
        for k, kid in zip(keys, ids):
            st = lamps.setdefault(kid, {"on": None, "cand": None, "n": 0})
            now = key_lamp(gray, k["box"], st["on"] if st["cand"] is None else st["cand"])
            k["lamp"] = now
            if st["on"] is None:
                st["on"] = now
            elif now is not None and now != st["on"]:
                st["n"] = st["n"] + 1 if st["cand"] == now else 1
                st["cand"] = now
                if st["n"] >= V["key_change_frames"]:
                    st.update(on=now, cand=None, n=0)
                    if steady:
                        mem.start_press(kid)
                        mem.press["t"] = t
                        events.append({"t": round(t, 2), "event": "press", "key": kid, "lamp": "on" if now else "off"})
            else:
                st.update(cand=None, n=0)
        lights = mem.public()
        fixed = {j: mem.verified[kid] for j, kid in enumerate(ids) if kid in mem.verified}
        srv.link(keys, lights, probs, fixed)
        for k, kid in zip(keys, ids):
            k["id"] = kid
            k["link"]["label"] = srv.DEVICE_KO.get(k["link"]["device"], k["link"]["device"])
        for l in lights:
            l["label"] = srv.DEVICE_KO.get(l["device"], l["device"])
            if l.get("thumb") == shown.get(l["id"]):      # keep a thumbnail only when it changes
                l.pop("thumb", None)
            else:
                shown[l["id"]] = l["thumb"]
        press = mem.press_state()
        if press and press["status"] == "found" and not any(e["event"] == "verified" and e["key"] == press["key"] and e["light"] == press["light"] for e in events):
            events.append({"t": round(t, 2), "event": "verified", "key": press["key"], "light": press["light"], "change": press["change"]})
        busy = bool(boxes) or any(o["conf"] >= V["busy_outlet_conf"] for o in outlets) or \
            any(f["conf"] >= V["busy_light_conf"] for f in found) or bool(press and press["status"] == "waiting")
        out.append({"t": t, "boxes": boxes, "outlets": outlets, "lights": lights, "press": press, "busy": busy,
                    "verified": dict(mem.verified)})
        if i % 150 == 0:
            print(f"  {t:6.1f}s  controls {len(boxes)}  lights {len(lights)}  press {press and press['status']}", flush=True)
    return out, events


def _cover(a, b):
    """Share of b covered by a: an outlet box on a detected control is that control."""
    iw = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    return iw * ih / max(b[2] * b[3], 1e-9) > 0.3


def speeds(res):
    """1 where something is in view (with V['pad_s'] around it), V['fast'] elsewhere; short quiet runs stay at 1."""
    n, pad = len(res), round(V["pad_s"] * V["fps"])
    busy = np.array([r["busy"] for r in res])
    near = np.zeros(n, bool)
    for i in np.nonzero(busy)[0]:
        near[max(0, i - pad):i + pad + 1] = True
    sp = np.where(near, 1, V["fast"])
    i = 0
    while i < n:
        j = i
        while j < n and sp[j] == sp[i]:
            j += 1
        if sp[i] != 1 and j - i < V["min_fast_s"] * V["fps"]:
            sp[i:j] = 1
        i = j
    return sp


def cut_speeds(n):
    """--keep at normal speed, the rest at the one speed that makes the video --target-s long."""
    keep = np.zeros(n, bool)
    for part in A.keep.split(","):
        a, b = (float(x) for x in part.split("-"))
        keep[int(a * V["fps"]):int(b * V["fps"])] = True
    left = A.target_s - keep.sum() / V["fps"]
    fast = max(1.0, (~keep).sum() / V["fps"] / max(left, 0.5))
    return np.where(keep, 1.0, fast)


def font(size):
    return ImageFont.truetype(FONT, size)


F, FS, FB = font(17), font(14), font(22)


def dashed(d, box, col, W, H, width=3):
    x0, y0, x1, y1 = box[0] * W, box[1] * H, (box[0] + box[2]) * W, (box[1] + box[3]) * H
    for (a, b) in (((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))):
        L = max(abs(b[0] - a[0]), abs(b[1] - a[1]))
        for s in np.arange(0, L, 12):
            e = min(s + 6, L)
            d.line([(a[0] + (b[0] - a[0]) * s / L, a[1] + (b[1] - a[1]) * s / L), (a[0] + (b[0] - a[0]) * e / L, a[1] + (b[1] - a[1]) * e / L)], fill=col, width=width)


def tag(d, x, y, text, col, f=F):
    tb = d.textbbox((x, y), text, font=f)
    d.rectangle([tb[0] - 4, tb[1] - 3, tb[2] + 4, tb[3] + 3], fill=(0, 0, 0, 170))
    d.text((x, y), text, font=f, fill=col)


def draw(img, r, speed, thumbs, recent):
    W, H = img.size
    PANEL = 150
    canvas = Image.new("RGB", (W, H + PANEL), (18, 18, 20))
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas, "RGBA")
    for b in r["outlets"]:
        x, y, w, h = b["box"]
        d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=COL["outlet"], width=3)
        tag(d, x * W + 3, max(0, y * H - 24), f"콘센트 {b['conf']:.2f}", COL["outlet"], FS)
    byid = {l["id"]: l for l in r["lights"]}
    for l in r["lights"]:
        if l["box"] is None:
            continue
        x, y, w, h = l["box"]
        state = "켜짐" if l["on"] else ("꺼짐" if l["on"] is not None else "?")
        if l["est"]:
            dashed(d, l["box"], COL["light"], W, H)
            tag(d, x * W + 3, y * H + 3, f"#{l['id']} {l['label']} 위치 추정 · {state}", COL["light"], FS)
        else:
            d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=COL["light"], width=3)
            tag(d, x * W + 3, y * H + 3, f"#{l['id']} {l['label']} {l['conf']:.2f} · {state}", COL["light"], FS)
    for b in r["boxes"]:
        x, y, w, h = b["box"]
        col = COL.get(b["kind"], (255, 255, 255))
        d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=col, width=3)
        if b["kind"] != "switch":
            tag(d, x * W + 3, max(0, y * H - 26), f"{b['label']} {b['conf']:.2f}", col)
            continue
        lk = b["link"]
        tgt = f"#{lk['light']} " if lk.get("light") is not None else ""
        if lk.get("verified"):
            txt, c = f"키 {b['gang_index'] + 1}/{b['gang_count']} → {tgt}{lk['label']} 확정", COL["ok"]
        else:
            txt, c = f"키 {b['gang_index'] + 1}/{b['gang_count']} → {tgt}{lk['label']} {round(lk['p'] * 100)}% 추정", COL["check"] if lk["check"] else col
            if lk["check"]:
                txt += " · 눌러서 확인"
        lamp = b.get("lamp")
        if lamp is not None:
            txt += " · 표시등 " + ("켜짐" if lamp else "꺼짐")
        tag(d, max(2, min(x * W, W - 250)), (y + h) * H + 4 + 26 * b["gang_index"], txt, c, FS)
        lt = byid.get(lk.get("light"))
        if lt and lt["box"] is not None:
            a = ((x + w / 2) * W, (y + h / 2) * H)
            e = ((lt["box"][0] + lt["box"][2] / 2) * W, (lt["box"][1] + lt["box"][3] / 2) * H)
            d.line([a, e], fill=c, width=3)
    # top: stage and speed
    p = r["press"]
    if p and p["status"] == "waiting":
        stage, sc = f"2 확인 · {p['key'].split(':')[1]} 눌림 감지 → 바뀌는 광원 찾는 중", COL["check"]
    elif recent:
        stage, sc = recent, COL["ok"]
    else:
        stage, sc = "1 추정 · 스위치와 광원을 보고 연결을 추측", (235, 235, 235)
    d.rectangle([0, 0, W, 40], fill=(0, 0, 0, 160))
    d.text((10, 8), stage, font=F, fill=sc)
    d.text((W - 70, 8), f"{r['t']:5.1f}s", font=FS, fill=(200, 200, 200))
    if speed > 1:
        tag(d, W - 92, 50, f"▶▶ {speed}배속", (255, 255, 255), FB)
    # bottom: the lights remembered so far
    y0 = H + 8
    d.text((10, y0), "기억한 광원", font=FS, fill=(170, 170, 170))
    vx = 10
    for l in r["lights"][:6]:
        if l["id"] in thumbs:
            canvas.paste(thumbs[l["id"]], (vx, y0 + 24))
        state = "켜짐" if l["on"] else ("꺼짐" if l["on"] is not None else "?")
        d.text((vx, y0 + 100), f"#{l['id']} {state}", font=FS, fill=COL["light"])
        vx += 86
    keys = [f"{k.split(':')[1]}→#{v}" if v is not None else f"{k.split(':')[1]}→없음" for k, v in r["verified"].items()]
    if keys:
        d.text((10, y0 + 122), "확정: " + ", ".join(keys), font=FS, fill=COL["ok"])
    return canvas


def render(video, res, events, out_mp4):
    sp = cut_speeds(len(res)) if A.keep else speeds(res).astype(float)
    acc = 0.0
    thumbs = {}
    gen = frames(video, 0.1)
    W, H = next(gen).size
    gen.close()
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H + 150}",
                            "-r", str(V["fps"]), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out_mp4],
                           stdin=subprocess.PIPE)
    shown = 0
    for i, img in enumerate(frames(video, A.max_s)):
        if i >= len(res):
            break
        r = res[i]
        for l in r["lights"]:
            if l.get("thumb"):
                thumbs[l["id"]] = Image.open(io.BytesIO(base64.b64decode(l["thumb"].split(",", 1)[1]))).convert("RGB")
        acc += 1 / sp[i]
        if acc < 1:
            continue
        acc -= 1
        ev = [e for e in events if e["event"] == "verified" and 0 <= r["t"] - e["t"] < 4]
        recent = f"확정 · {ev[-1]['key'].split(':')[1]} → 광원 #{ev[-1]['light']} ({'켜짐' if ev[-1]['change'] == 'off_to_on' else '꺼짐'} 확인)" if ev else None
        enc.stdin.write(draw(img, r, round(sp[i]), thumbs, recent).tobytes())
        shown += 1
    enc.stdin.close(); enc.wait()
    return shown, int((sp > 1).sum())


if __name__ == "__main__":
    out = Path(A.out); out.mkdir(parents=True, exist_ok=True)
    name = Path(A.video).stem
    cache = out / f".{name}_analysis.json"
    if A.reuse and cache.exists():
        res, events = json.loads(cache.read_text())
    else:
        print(name, "analysing", flush=True)
        res, events = analyse(A.video)
        cache.write_text(json.dumps([res, events]))
    with open(out / f"{name}_events.jsonl", "w") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(name, "rendering", flush=True)
    shown, fast = render(A.video, res, events, str(out / (f"{name}_{round(A.target_s)}s.mp4" if A.keep else f"{name}_run.mp4")))
    print(f"{name}: {len(res)} frames, {fast} in fast stretches, {shown} written; events {len(events)}")
    for e in events:
        print("  ", e)
