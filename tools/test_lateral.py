"""Checks for extension A (CLIP_custom/clip/lateral.py). Run before training; takes under a minute on CPU.

  1. At initialisation the extension changes nothing: with every combination of lateral / fusion, the model's output
     equals the baseline's for the same input.
  2. t2s takes each spatial frame's information from the right grid cell (spatial frame j <-> grid cell 2j).
  3. s2t puts each spatial frame's information into the right grid cell.

Usage (from the repository root):
    python tools/test_lateral.py
"""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from CLIP_custom.clip import clip                    # noqa: E402
from CLIP_custom.clip.lateral import Lateral, add_extension, SPATIAL_CELLS  # noqa: E402


def build():
    torch.manual_seed(0)                             # same random head / adapter weights in every build
    model, _ = clip.load('ViT-B/16', device='cpu', num_classes=51, num_frame=9,
                         adapter='dualpath-res', temporal_pos='clip+sin')
    return model.eval()


def test_starts_at_baseline():
    torch.manual_seed(0)
    x = torch.randn(2 * 9, 3, 224, 224)              # 2 videos x (1 grid + 8 frames)
    with torch.no_grad():
        ref = build().encode_image(x)
        for lateral, fusion in [('t2s', 'concat'), ('s2t', 'concat'), ('both', 'concat'), ('none', 'gate'), ('both', 'gate')]:
            model = build()
            add_extension(model, lateral=lateral, blocks=[3, 6, 12], fusion=fusion)
            out = model.encode_image(x)
            diff = (out - ref).abs().max().item()
            assert diff < 1e-5, (lateral, fusion, diff)
            print('  ok  lateral=%-4s fusion=%-6s max difference from baseline %.2e' % (lateral, fusion, diff))


def tokens(B, g, D, fill):
    """[N, B, T, D] block output with 1 grid + 8 frames; fill(t_or_s, frame, y, x) -> feature vector of length D."""
    x = torch.zeros(g * g + 1, B, 9, D)
    for f in range(9):
        for y in range(g):
            for xx in range(g):
                x[1 + y * g + xx, :, f] = fill(f, y, xx)
    return x


def test_t2s_mapping():
    g, D, B = 14, 8, 1
    lat = Lateral(D, 't2s')
    lat.t2s = nn.Identity()                          # pass the grid's values straight through
    # grid patch tokens carry their own (row, col); the 8 frames are zero
    x = tokens(B, g, D, lambda f, y, xx: torch.tensor([y, xx] + [0] * (D - 2), dtype=torch.float) if f == 0 else torch.zeros(D))
    out = lat(x.reshape(g * g + 1, B * 9, D), Tt=1).reshape(g * g + 1, B, 9, D)
    for j, k in enumerate(SPATIAL_CELLS):
        r, c = divmod(k, 4)
        got = out[1:, 0, 1 + j, :2].mean(0)          # mean grid (row, col) that frame j received
        want = torch.tensor([r * 3.5 + 1.25, c * 3.5 + 1.25])
        assert (got - want).abs().max() < 0.6, (j, k, got, want)
    print('  ok  t2s: spatial frame j receives grid cell 2j (checked all 8 frames)')


def test_s2t_mapping():
    g, D, B = 14, 8, 1
    lat = Lateral(D, 's2t')
    lat.s2t = nn.Identity()
    # spatial frame j's patch tokens all carry the value j; the grid is zero
    x = tokens(B, g, D, lambda f, y, xx: torch.full((D,), float(f - 1)) if f >= 1 else torch.zeros(D))
    out = lat(x.reshape(g * g + 1, B * 9, D), Tt=1).reshape(g * g + 1, B, 9, D)
    grid = out[1:, 0, 0, 0].reshape(g, g)
    # grid patches fully inside one cell: (0,0) is in cell 0 -> frame 0; (13,13) in cell 15 -> frame 7;
    # (0,13) in cell 3 -> frame 1; (13,0) in cell 12 -> frame 6
    for (y, xx), want in {(0, 0): 0, (13, 13): 7, (0, 13): 1, (13, 0): 6}.items():
        assert abs(grid[y, xx].item() - want) < 1e-5, ((y, xx), grid[y, xx].item(), want)
    print('  ok  s2t: grid cells receive the right spatial frames (checked the four corners)')


if __name__ == '__main__':
    print('1. extension starts exactly at the baseline')
    test_starts_at_baseline()
    print('2. temporal -> spatial mapping')
    test_t2s_mapping()
    print('3. spatial -> temporal mapping')
    test_s2t_mapping()
    print('all checks passed')
