"""FR-02: link a key to the device it runs. A guess stays unconfirmed until a press changes something.
Pictures here are drawn with numpy; no home photo is used (C-05)."""
import numpy as np
from PIL import Image

from settings import S

L = S["lights"]


def frame(light_on, box=(0.4, 0.1, 0.2, 0.1), base=0.15):
    g = np.full((240, 320), base, np.float32)
    if light_on:
        x, y, w, h = box
        g[int(y * 240):int((y + h) * 240), int(x * 320):int((x + w) * 320)] = 0.98
    return Image.fromarray((g * 255).astype(np.uint8)).convert("RGB")


def test_fr02_guess_is_never_certain_before_a_press():
    # FR-02: a candidate starts unconfirmed: the prior never gives a class probability of 1
    from linker import CLASSES, Prior
    pr = Prior()
    for _ in range(50):
        pr.add("bedroom", 2, 0, "ceiling_light")
    p = pr.probs("bedroom", 2, 0)
    assert abs(sum(p.values()) - 1) < 1e-6 and set(p) == set(CLASSES)
    assert max(p, key=p.get) == "ceiling_light" and p["ceiling_light"] < 1


def test_fr02_weak_link_asks_for_a_press_and_a_press_fixes_it():
    # FR-02: a weak guess is marked for a check; a link verified by a press is kept with verified_p
    from finder import link
    probs = [{"ceiling_light": 0.2, "floor_lamp": 0.2, "other": 0.6}]
    lights = [{"id": 7, "device": "ceiling_light", "conf": 0.9}]
    k = link([{"kind": "switch"}], lights, probs)[0]["link"]
    assert k["check"] is True and not k.get("verified")
    k = link([{"kind": "switch"}], lights, probs, fixed={0: 7})[0]["link"]
    assert k == {"light": 7, "device": "ceiling_light", "p": L["verified_p"], "verified": True, "check": False}


def test_fr02_press_verifies_the_light_that_changed():
    # FR-02: after a press, a remembered light that turns on is linked to the key (Verified)
    from memory import RoomMemory
    m = RoomMemory()
    box = [0.4, 0.1, 0.2, 0.1]
    seen = lambda: [{"box": box, "conf": 0.8, "device": "ceiling_light"}]
    for _ in range(L["memory"]["min_hits"]):
        m.update(seen(), frame(False, box))
    assert [x["on"] for x in m.known()] == [False]
    m.start_press("bedroom:1/2")
    for _ in range(L["state"]["change_frames"]):
        m.update(seen(), frame(True, box))
    st = m.press_state()
    assert st["status"] == "found" and st["change"] == "off_to_on"
    assert m.verified == {"bedroom:1/2": st["light"]}


def test_fr02_no_change_means_no_link():
    # FR-02: without a change the press stays open and nothing is verified
    from memory import RoomMemory
    m = RoomMemory()
    box = [0.4, 0.1, 0.2, 0.1]
    for _ in range(4):
        m.update([{"box": box, "conf": 0.8, "device": "ceiling_light"}], frame(False, box))
        if m.press is None:
            m.start_press("bedroom:1/2")
    assert m.press_state()["status"] == "waiting" and m.verified == {}


def test_fr02_change_check_names_the_lamp_with_a_reason(tmp_path):
    # FR-02: the before/after check reports the change, the lamp whose box changed, a confidence and a reason (A-02)
    from change_check import compare
    box = (0.4, 0.1, 0.2, 0.1)
    frame(False, box, 0.3).save(tmp_path / "b.png"); frame(True, box, 0.3).save(tmp_path / "a.png")
    devs = [{"name": "ceiling_light", "bbox": list(box)}, {"name": "floor_lamp", "bbox": [0.0, 0.7, 0.1, 0.2]}]
    r = compare(tmp_path / "b.png", tmp_path / "a.png", devs)
    assert r["changed"] and r["change"] == "off_to_on" and r["device"] == "ceiling_light"
    assert 0 <= r["confidence"] <= 1 and r["reason"]
    same = compare(tmp_path / "b.png", tmp_path / "b.png", devs)
    assert not same["changed"] and same["device"] is None and 0 <= same["confidence"] <= 1 and same["reason"]
