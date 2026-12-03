"""The model files the Engine loads besides the YOLO detectors: the learned effect check (FR-08, M-S5),
built here as a stand-in, and the demo room's ceiling-light detector (FR-02) when its file is present."""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from ai_engine import Engine, EngineError  # noqa: E402
from ai_engine import effect  # noqa: E402
from tests.test_engine import img  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = yaml.safe_load((ROOT / "settings.yaml").read_text())


@pytest.fixture
def effect_file(tmp_path):
    p = tmp_path / "effect.pt"
    torch.manual_seed(0)
    torch.save(effect.build(pretrained=False).state_dict(), p)
    return p


def settings(**over):
    s = copy.deepcopy(SETTINGS)
    s["paths"].update(detector_weights=None, people_weights=None, devices_weights=None, state_weights=None)
    s["paths"].update(over.pop("paths", {}))
    for k, v in over.items():
        s[k].update(v)
    return s


@pytest.mark.fr("FR-08")
def test_the_learned_check_is_the_main_check_of_a_light_and_the_brightness_the_second(effect_file):
    e = Engine.load(settings(paths={"effect_weights": str(effect_file)}, check={"learned": True}))
    r = e.check_effect([img(40)], [img(200)], (0.3, 0.2, 0.6, 0.6), "light", "on")
    assert {"learned_turned", "learned_none", "brightness_change"} <= set(r.measures)
    assert r.second == "yes"  # the lamp-area brightness measure, now the second check
    assert r.main in ("yes", "no", "unsure")
    assert r.reason.startswith("learned check:")
    assert r.disagree == (r.main in ("yes", "no") and r.main != "yes")
    assert e.versions()["effect"].startswith("effect.pt sha256:")


@pytest.mark.fr("FR-08")
def test_without_the_switch_the_learned_file_is_not_loaded():
    e = Engine.load(settings(paths={"effect_weights": "models/not-there.pt"}))  # check.learned is false
    r = e.check_effect([img(40)], [img(200)], (0.3, 0.2, 0.6, 0.6), "light", "on")
    assert r.main == "yes" and "learned_turned" not in r.measures


def test_the_learned_switch_with_a_missing_file_fails_the_load():
    with pytest.raises(EngineError, match="missing"):
        Engine.load(settings(paths={"effect_weights": "models/not-there.pt"}, check={"learned": True}))


def test_the_engine_model_matches_the_training_model(effect_file):
    """effect_check/learned.py saves the weights this module loads: the same layers and names."""
    sd = torch.load(effect_file)
    assert set(sd) == set(effect.build(pretrained=False).state_dict())


LIGHT = ROOT / "models" / "light-yolo11n-hn2.pt"


@pytest.mark.fr("FR-02")
@pytest.mark.skipif(not LIGHT.exists(), reason="models/light-yolo11n-hn2.pt is git-ignored; fetch it from models-lfs")
def test_the_ceiling_light_detector_loads_and_names_lights():
    pytest.importorskip("ultralytics")
    e = Engine.load(settings(paths={"devices_weights": str(LIGHT)}))
    assert e._m["devices"].names == {0: "ceiling_light"}
    assert e.detect_devices(img(30, 480, 640)) == []  # a dark frame has no lit panel
    assert e.versions()["devices"].startswith("light-yolo11n-hn2.pt sha256:")
    assert e.s["devices"]["types"]["ceiling_light"] == "light"


STATE = ROOT / "models" / "state-yolo11n-cls.pt"
CROPS = ROOT / "data" / "state" / "crops" / "test"


@pytest.mark.fr("FR-01")
@pytest.mark.skipif(not STATE.exists() or not CROPS.exists(), reason="the state model and its test crops are git-ignored")
def test_the_state_classifier_reads_held_out_keys():
    pytest.importorskip("ultralytics")
    import cv2

    e = Engine.load(settings(paths={"state_weights": str(STATE)}))
    right = total = 0
    for f in sorted(CROPS.glob("*/*.jpg")):
        crop = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_COLOR)
        r = e.read_state(crop, "switch")
        total += 1
        right += r.state == f.parent.name
    assert total == 42 and right >= 39  # 40 of 42 when trained; unknown counts as wrong
    assert e.read_state(crop, "toggle").state == "unknown"  # trained on switches only
