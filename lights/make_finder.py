"""Bake the light prompts of settings.yaml into a YOLO-World model, so the demo needs no text encoder.

    python lights/make_finder.py             # reads paths.light_base, writes paths.light_weights
    python lights/make_finder.py --outlets   # outlet prompts of video:, writes paths.outlet_weights

The first run downloads the CLIP text model (about 340 MB) through Ultralytics.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from settings import S, path   # noqa: E402
from ultralytics import YOLOWorld   # noqa: E402

if __name__ == "__main__":
    outlets = "--outlets" in sys.argv
    out = path("outlet_weights" if outlets else "light_weights")
    m = YOLOWorld(str(path("light_base")))
    m.set_classes(S["video"]["outlet_prompts"] if outlets else list(S["lights"]["prompts"]))
    m.save(str(out))
    print("saved", out)
