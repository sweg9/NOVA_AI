"""FR-01: find controls of three kinds. No home photo is used here (C-05)."""
import pytest

from settings import S, path


def test_fr01_three_control_kinds_in_data_model_order():
    # FR-01: the detector classes are the three control kinds, spelled as in data-model.md
    assert S["detector"]["classes"] == ["switch", "toggle", "power_strip"]


def test_fr01_eval_split_never_used_for_model_choice():
    # FR-01: team eval records go to test only; revise records go to train or val, a whole burst together
    from build_yolo import team_split
    assert all(team_split({"split": "eval", "image_id": f"e{i}", "burst": f"b{i}"}) == "test" for i in range(50))
    revise = [team_split({"split": "revise", "image_id": f"r{i}", "burst": f"b{i % 7}"}) for i in range(70)]
    assert set(revise) <= {"train", "val"}
    for b in range(7):
        assert len({revise[i] for i in range(70) if i % 7 == b}) == 1


def test_fr01_val_share_close_to_setting():
    # FR-01: the val share of revise bursts follows detector.val_share
    from build_yolo import team_split
    n = 4000
    val = sum(team_split({"split": "revise", "image_id": str(i), "burst": f"burst-{i}"}) == "val" for i in range(n))
    assert abs(val / n - S["detector"]["val_share"]) < 0.02


def test_fr01_detector_weights_have_the_three_kinds():
    # FR-01: the weights in use name the same three kinds in the same order
    w = path("detector_weights")
    if not w.exists():
        pytest.skip("detector weights are git-ignored and not present")
    from ultralytics import YOLO
    assert [YOLO(str(w)).names[i] for i in range(3)] == S["detector"]["classes"]
