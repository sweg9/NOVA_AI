"""The model files the Engine loads with torch: DINOv2 fingerprints (FR-01, FR-09) and the learned
effect check (FR-08, M-S5). Small stand-ins are built here, so no download and no real weights."""

import copy
import io
from pathlib import Path

import numpy as np
import pytest
import yaml

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from ai_engine import Engine, EngineError, SavedControl  # noqa: E402
from ai_engine import effect  # noqa: E402
from tests.test_engine import Detects, img, noisy, switch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = yaml.safe_load((ROOT / "settings.yaml").read_text())


class TinyDino(torch.nn.Module):
    """Stands in for DINOv2 ViT-S/14: 1 x 3 x 224 x 224 in, 1 x 384 out."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.proj = torch.nn.Linear(3 * 8 * 8, 384)

    def forward(self, x):
        return self.proj(torch.nn.functional.adaptive_avg_pool2d(x, 8).flatten(1))


@pytest.fixture
def dino(tmp_path):
    p = tmp_path / "fingerprint.pt"
    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(TinyDino()), buf)
    p.write_bytes(buf.getvalue())
    return p


@pytest.fixture
def effect_file(tmp_path):
    p = tmp_path / "effect.pt"
    torch.manual_seed(0)
    torch.save(effect.build(pretrained=False).state_dict(), p)
    return p


def settings(**over):
    s = copy.deepcopy(SETTINGS)
    s["paths"].update(detector_weights=None, people_weights=None)
    s["paths"].update(over.pop("paths", {}))
    for k, v in over.items():
        s[k].update(v)
    return s


@pytest.mark.fr("FR-01")
def test_a_fingerprint_has_384_numbers_of_length_one_and_matches_itself(dino):
    e = Engine.load(settings(paths={"fingerprint_weights": str(dino)}))
    a, b = e.fingerprint(noisy(seed=1)), e.fingerprint(noisy(seed=2))
    assert len(a.vector) == 384 and abs(np.linalg.norm(a.vector) - 1) < 1e-5
    assert a.model == str(dino)
    assert a.similarity(a) == pytest.approx(1, abs=1e-5)
    assert a.similarity(b) < 0.999
    assert e.versions()["fingerprint"].startswith("fingerprint.pt sha256:")


@pytest.mark.fr("FR-09")
def test_refind_uses_the_fingerprint_once_the_model_is_there(dino):
    frame = noisy(seed=3)
    box = (0.41, 0.31, 0.46, 0.41)

    class WithDino(Detects):
        def __init__(self):
            base = Engine.load(settings(paths={"fingerprint_weights": str(dino)}))
            Engine.__init__(self, base.s, base.root, base._m, base._files)
            self.found = [switch(box)]

    e = WithDino()
    from ai_engine import images

    mine = e.fingerprint(images.crop(frame, box))
    same = e.refind_control(frame, SavedControl(kind="switch", box=(0.40, 0.30, 0.45, 0.40), fingerprint=mine))
    assert same.found and same.similarity == pytest.approx(1, abs=1e-4)
    other = e.fingerprint(img(30))
    if mine.similarity(other) < e.s["fingerprint"]["similarity_to_refind"]:
        diff = e.refind_control(frame, SavedControl(kind="switch", box=(0.40, 0.30, 0.45, 0.40), fingerprint=other))
        assert not diff.found and "looks different" in diff.reason


def test_a_broken_fingerprint_file_fails_the_load(tmp_path):
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a model")
    with pytest.raises(EngineError, match="could not load bad.pt"):
        Engine.load(settings(paths={"fingerprint_weights": str(bad)}))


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
