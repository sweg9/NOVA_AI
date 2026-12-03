"""DINOv2-small fingerprints of control crops (FR-01, FR-09; wiki: Models, M-S1a and fingerprints).

A fingerprint is the 384-number CLS embedding of DINOv2 ViT-S/14 for a 224 x 224 crop, scaled to length
1, so the dot product of two fingerprints is their cosine similarity (`Fingerprint.similarity`).

The enclave has no network, so the model is a TorchScript file built once on a machine with internet:

    python -m ai_engine.fingerprint --export models/fingerprint-dinov2s.pt

then named in `paths.fingerprint_weights` and built into the enclave image (git-ignored, like every
model file). `load` reads it on the CPU; nothing is downloaded at run time.
"""

import argparse
import io
from pathlib import Path

import numpy as np

SIZE = 224  # 16 x 14-pixel patches
DIM = 384
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load(path, device="cpu"):
    import torch

    # From bytes: TorchScript cannot open a path with non-ASCII letters on Windows (a Korean folder name).
    m = torch.jit.load(io.BytesIO(Path(path).read_bytes()), map_location=device)
    m.eval()
    return m


def to_input(crop_bgr):
    """A BGR uint8 crop as the 1 x 3 x 224 x 224 float tensor DINOv2 takes (ImageNet normalisation)."""
    import torch
    from PIL import Image

    rgb = np.ascontiguousarray(crop_bgr[..., ::-1])
    im = np.asarray(Image.fromarray(rgb).resize((SIZE, SIZE), Image.BICUBIC), dtype=np.float32) / 255
    x = (im - MEAN) / STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())[None]


def embed(model, crop_bgr, device="cpu"):
    """The fingerprint vector of one crop: 384 floats with length 1."""
    import torch

    with torch.no_grad():
        v = model(to_input(crop_bgr).to(device))
    v = v.reshape(-1).float().cpu().numpy()
    if v.shape[0] != DIM:
        raise ValueError(f"the fingerprint model gave {v.shape[0]} numbers, not {DIM}")
    n = float(np.linalg.norm(v))
    return tuple(float(x) for x in (v / n if n else v))


def export(out):
    """Downloads DINOv2 ViT-S/14 from torch hub and saves it as TorchScript (run once, with internet)."""
    import torch

    m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    m.eval()
    traced = torch.jit.trace(m, torch.zeros(1, 3, SIZE, SIZE))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.jit.save(traced, buf)
    Path(out).write_bytes(buf.getvalue())
    print(f"saved {out}; name it in paths.fingerprint_weights")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--export", required=True, metavar="FILE", help="where to save the TorchScript model")
    export(p.parse_args().export)
