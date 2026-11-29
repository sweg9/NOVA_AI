"""Stop a training run once its val score stops rising, and keep its best weights.

    python detector/stop_on_plateau.py PID      # PID of the running detector/train.py

Reads runs/<run_name>/results.csv after each epoch. The score is the one Ultralytics uses to pick
best.pt: 0.1 x mAP50 + 0.9 x mAP50-95 on the val split (held out from revise, never the team eval).
best.pt is written at the end of every epoch, so stopping between epochs loses nothing.
"""
import csv
import os
import signal
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from settings import S   # noqa: E402

T = S["detector"]["train"]
P = T["plateau"]
RESULTS = ROOT / "runs" / T["run_name"] / "results.csv"


def scores():
    if not RESULTS.exists():
        return []
    rows = list(csv.DictReader(RESULTS.open()))
    return [(int(float(r["epoch"])), 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"]))
            for r in rows]


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    pid = int(sys.argv[1])
    seen = 0
    while alive(pid):
        s = scores()
        if len(s) != seen:
            seen = len(s)
            best_ep, best = s[0]
            for ep, v in s[1:]:
                if v > best + P["min_gain"]:
                    best_ep, best = ep, v
            last = s[-1][0]
            print(f"epoch {last}: score {s[-1][1]:.4f}, best {best:.4f} at epoch {best_ep}", flush=True)
            if last >= P["min_epochs"] and last - best_ep >= P["flat_epochs"]:
                print(f"STOP: no gain over {P['min_gain']} for {last - best_ep} epochs; best epoch {best_ep}", flush=True)
                os.kill(pid, signal.SIGINT)
                for _ in range(60):
                    if not alive(pid):
                        break
                    time.sleep(1)
                if alive(pid):
                    os.kill(pid, signal.SIGTERM)
                break
        time.sleep(30)
    print("DONE", flush=True)
