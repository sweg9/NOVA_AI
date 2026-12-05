"""The learned effect check (M-S5) inside the Engine: the siamese MobileNetV3-small of
effect_check/learned.py, run on the before and after photos of a command (FR-08).

The model and its inputs are defined here once; effect_check/learned.py trains it and saves the weights
at `paths.effect_weights`. The Engine uses it only when `check.learned` is true, and then the file must
exist (a named file that is missing fails `Engine.load`). Nothing is downloaded: the network is built
without ImageNet weights and the trained weights replace them.
"""

import numpy as np

SCENE = (192, 144)
CROP = 96
PHOTO = (384, 288)
LABELS = ["none", "off_to_on", "on_to_off"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build(pretrained=False):
    import torch
    import torch.nn as nn
    import torchvision

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    class Siamese(nn.Module):
        def __init__(self):
            super().__init__()
            m = torchvision.models.mobilenet_v3_small(weights="IMAGENET1K_V1" if pretrained else None)
            self.f = nn.Sequential(m.features, nn.AdaptiveAvgPool2d(1), nn.Flatten())

            def head():
                return nn.Sequential(nn.Linear(576 * 3 + 4, 192), nn.ReLU(), nn.Dropout(0.2), nn.Linear(192, 3))

            self.scene, self.lamp = head(), head()

        def forward(self, b, a, st, which):
            fb, fa = self.f((b - mean.to(b)) / std.to(b)), self.f((a - mean.to(a)) / std.to(a))
            z = torch.cat([fa - fb, fa, fb, st], 1)
            return (self.scene if which == "scene" else self.lamp)(z)

    return Siamese()


def load(path, device="cpu"):
    import torch

    m = build(pretrained=False)
    m.load_state_dict(torch.load(str(path), map_location=device))
    m.to(device)
    m.eval()
    return m


def to_tensor(rgb):
    import torch

    return torch.from_numpy(np.asarray(rgb, dtype=np.float32) / 255).permute(2, 0, 1)


def stats(b, a):
    import torch

    d = (a - b).mean(0).flatten()
    return torch.stack([d.mean(), d.abs().mean(), d.quantile(0.95), d.quantile(0.05)]) * 10


def crop_box(box, W, H):
    """A square around the device box, 1.6 times its longer side, as in training. `box` is x1 y1 x2 y2."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 * W, (y1 + y2) / 2 * H
    s = max((x2 - x1) * W, (y2 - y1) * H) * 1.6 + 8
    return int(cx - s / 2), int(cy - s / 2), int(cx + s / 2), int(cy + s / 2)


def _pil(bgr):
    from PIL import Image

    return Image.fromarray(np.ascontiguousarray(bgr[..., ::-1])).resize(PHOTO, Image.BILINEAR)


def probabilities(model, before_bgr, after_bgr, device_box, device="cpu"):
    """P(none, off_to_on, on_to_off) of the device area (lamp head) and of the whole view (scene head)."""
    import torch
    import torch.nn.functional as F

    B, A = _pil(before_bgr), _pil(after_bgr)
    sb, sa = to_tensor(B.resize(SCENE)), to_tensor(A.resize(SCENE))
    box = crop_box(device_box, *PHOTO)
    cb, ca = to_tensor(B.crop(box).resize((CROP, CROP))), to_tensor(A.crop(box).resize((CROP, CROP)))
    with torch.no_grad():
        scene = F.softmax(model(sb[None].to(device), sa[None].to(device), stats(sb, sa)[None].to(device), "scene"), 1)
        lamp = F.softmax(model(cb[None].to(device), ca[None].to(device), stats(cb, ca)[None].to(device), "lamp"), 1)
    return lamp[0].cpu().numpy().tolist(), scene[0].cpu().numpy().tolist()
