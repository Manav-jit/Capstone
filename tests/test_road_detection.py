import os
import sys
import types
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend"))

from PIL import Image  # noqa: E402
from segmentation_model import SegmentationEstimator  # noqa: E402


class _StubModel(nn.Module):
    """Returns fixed 3-class logits shaped to match SegFormer output (H/4, W/4)."""

    def __init__(self, logits_chw):
        super().__init__()
        self._logits = logits_chw  # (3, H, W) tensor

    def forward(self, pixel_values):
        b, _, h, w = pixel_values.shape
        out = self._logits[:, :h, :w]
        if out.shape[1] < h or out.shape[2] < w:
            pad_h, pad_w = h - out.shape[1], w - out.shape[2]
            out = torch.nn.functional.pad(out, (0, pad_w, 0, pad_h), value=0.0)
        return types.SimpleNamespace(logits=out.unsqueeze(0).repeat(b, 1, 1, 1))


def _make_estimator(logits_chw):
    est = SegmentationEstimator.__new__(SegmentationEstimator)
    est.aerial = True
    est.model = _StubModel(logits_chw)
    return est


def test_blended_returns_probability_array():
    logits = torch.zeros((3, 512, 512), dtype=torch.float32)
    logits[0] = 1.0
    est = _make_estimator(logits)
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    probs = est._segment_aerial_blended(rgb, 512)
    assert probs.shape == (3, 512, 512)
    assert probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-4)


def test_tiled_returns_probability_array_at_original_resolution():
    logits = torch.zeros((3, 512, 512), dtype=torch.float32)
    logits[2] = 2.0
    est = _make_estimator(logits)
    rgb = np.zeros((300, 350, 3), dtype=np.uint8)
    probs = est._segment_aerial_tiled(rgb, 512)
    assert probs.shape == (3, 300, 350)
    assert probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=0), 1.0, atol=1e-4)


def test_road_mask_recovers_low_confidence_bright_ridge():
    h, w = 256, 256
    rgb = np.full((h, w, 3), 60, dtype=np.uint8)
    # Bright rural road stripe running vertically
    rgb[:, 125:131, :] = 220

    # Background strictly dominates road everywhere (argmax finds 0 road pixels),
    # while road probability is slightly elevated along the bright stripe.
    probs = np.zeros((3, h, w), dtype=np.float32)
    probs[0] = 0.70
    probs[1] = 0.05
    probs[2] = 0.25
    probs[0, :, 124:132] = 0.55
    probs[1, :, 124:132] = 0.25
    probs[2, :, 124:132] = 0.20

    est = _make_estimator(torch.zeros((3, 512, 512)))
    road = est._road_mask(probs, rgb)
    assert road.dtype == bool
    assert road.shape == (h, w)
    assert road[:, 125:131].mean() > 0.8


def test_segment_image_preserves_building_and_prioritizes_road():
    h, w = 128, 128
    # Construct logits: top-left building (class 2), bright vertical road stripe with
    # slight road prob (never wins argmax over building), background elsewhere.
    logits = torch.zeros((3, 512, 512), dtype=torch.float32)
    logits[0] = 3.0   # bg
    logits[1] = -1.0  # road weak everywhere
    logits[2] = -1.0
    # Strong building region on top-left covering rows 10..60, cols 10..60
    logits[0, 10:60, 10:60] = 0.0
    logits[2, 10:60, 10:60] = 3.0
    # Slightly elevated road probability along cols 50..56 (overlaps building edge)
    logits[1, :, 50:56] = 2.0

    rgb = np.full((h, w, 3), 50, dtype=np.uint8)
    rgb[:, 50:56, :] = 230
    est = _make_estimator(logits)
    out = est.segment_image(Image.fromarray(rgb))
    assert out.shape == (h, w)
    assert out.dtype == np.uint8
    # Building pixels outside road remain 90
    assert (out[20:50, 15:40] == 90).all()
    # Road stripe is detected as 150 and overrides building where they overlap
    assert (out[:, 50:56] == 150).mean() > 0.8
    assert not ((out == 90) & (out == 150)).any()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
