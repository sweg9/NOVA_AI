"""Test setup: the modules import each other by folder, as demo/server.py does."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "detector", ROOT / "linker", ROOT / "effect_check", ROOT / "lights"):
    sys.path.insert(0, str(p))
