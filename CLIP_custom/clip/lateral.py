"""Extension A: cross-path lateral connections (SlowFast-style) and learned path fusion for DualPath.

Nothing in model.py is changed. The extension is attached to a model built by clip.load() through forward hooks:
    model = clip.load(...)[0]
    add_extension(model, lateral='t2s', blocks=[6, 12], fusion='gate')
With lateral='none' and fusion='concat', nothing is attached and the model is exactly the baseline.

Lateral connection (after each chosen block, in the dual-path layout of 1 grid image + 8 frames per video)
    The 16 frames sit in the grid image as a 4x4 layout; spatial frame j is frame 2j, i.e. grid cell 2j.
    t2s  temporal -> spatial: the grid's 14x14 patch tokens are upsampled to 56x56, so every cell becomes 14x14 tokens
         aligned with the patches of its frame. The cell of each spatial frame is passed through a small adapter and
         added to that frame's patch tokens; the temporal [CLS] token is added the same way to each frame's [CLS].
    s2t  spatial -> temporal: the 8 frames' patch tokens are placed in their grid cells (frames that are not in the
         spatial path, 2j+1, reuse frame 2j), pooled 4x back to 14x14 and added to the grid's patch tokens through an
         adapter; the mean of the 8 spatial [CLS] tokens is added to the temporal [CLS].
    both both of the above, computed from the same block output and added together.
    Each connection is an Adapter (LayerNorm -> 768->128 -> GELU -> 128->768) whose up-projection starts at zero,
    so at the start of training every connection adds exactly 0 and the model equals the baseline.

Fusion (before the classifier head)
    concat  the released head input [temporal | spatial] (baseline)
    gate    per video, a linear layer on [temporal | spatial] gives two weights g = 2*sigmoid(z), one per path, that
            scale the two halves before the head. z starts at 0, so g starts at (1, 1): again exactly the baseline.

All new parameters are created after the CLIP weights are frozen, so they are trainable. They are saved in the
checkpoint as visual.lateral.* and visual.fusion_gate.*; a checkpoint made with the extension must be loaded into a
model built with the same settings.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import Adapter

GRID = 4                                   # 4x4 grid of 16 frames
SPATIAL_CELLS = list(range(0, 16, 2))      # spatial frames 0, 2, ..., 14 = grid cells 0, 2, ..., 14
CELL_OF_GRID = [k // 2 for k in range(16)] # s2t: which spatial frame fills each of the 16 cells


class Lateral(nn.Module):
    """Exchange between the two paths after one transformer block. Input/output: [N+1, B*(Tt+8), D]."""

    def __init__(self, d_model, direction, bottleneck=128, dropout=0.1):
        super().__init__()
        self.t2s = Adapter(d_model, bottleneck, dropout, adapter_layernorm_option='in') if direction in ('t2s', 'both') else None
        self.s2t = Adapter(d_model, bottleneck, dropout, adapter_layernorm_option='in') if direction in ('s2t', 'both') else None

    def forward(self, x, Tt):
        if Tt != 1:
            raise ValueError('lateral connections assume one 4x4 grid per video (--num_frames 16), got Tt=%d' % Tt)
        N, BT, D = x.shape
        T = Tt + 8
        B = BT // T
        g = int(round((N - 1) ** 0.5))     # 14 patches per side
        x = x.reshape(N, B, T, D)
        t, s = x[:, :, :Tt], x[:, :, Tt:]  # [N, B, 1, D], [N, B, 8, D]
        dt = ds = None

        if self.t2s is not None:
            tp = t[1:, :, 0].permute(1, 2, 0).reshape(B, D, g, g)                        # grid patches as a map
            up = F.interpolate(tp.float(), scale_factor=GRID, mode='bilinear', align_corners=False)   # [B, D, 4g, 4g]
            cells = up.reshape(B, D, GRID, g, GRID, g).permute(0, 2, 4, 1, 3, 5).reshape(B, GRID * GRID, D, g, g)
            cells = cells[:, SPATIAL_CELLS]                                               # [B, 8, D, g, g]
            cells = cells.permute(3, 4, 0, 1, 2).reshape(g * g, B, 8, D)                  # row-major patch order
            cls = t[0:1, :, 0].unsqueeze(2).expand(1, B, 8, D).float()                    # temporal [CLS] to every frame
            ds = self.t2s(torch.cat([cls, cells], 0))                                     # [N, B, 8, D]

        if self.s2t is not None:
            sp = s[1:].permute(1, 2, 3, 0).reshape(B, 8, D, g, g)                         # each frame's patches as a map
            full = sp[:, CELL_OF_GRID]                                                    # [B, 16, D, g, g]
            canvas = full.reshape(B, GRID, GRID, D, g, g).permute(0, 3, 1, 4, 2, 5).reshape(B, D, GRID * g, GRID * g)
            down = F.adaptive_avg_pool2d(canvas.float(), g)                               # [B, D, g, g]
            down = down.reshape(B, D, g * g).permute(2, 0, 1)                             # [g*g, B, D]
            cls = s[0].float().mean(1, keepdim=False).unsqueeze(0)                        # mean spatial [CLS]
            dt = self.s2t(torch.cat([cls, down], 0)).unsqueeze(2)                         # [N, B, 1, D]

        if ds is not None:
            s = s + ds.to(s.dtype)
        if dt is not None:
            t = t + dt.to(t.dtype)
        return torch.cat([t.to(x.dtype), s.to(x.dtype)], 2).reshape(N, BT, D)


def add_extension(model, lateral='none', blocks=(3, 6, 9), fusion='concat', bottleneck=128):
    """Attach lateral connections and/or gated fusion to a DualPath model built by clip.load(). Returns the model."""
    v = model.visual
    if lateral == 'none' and fusion == 'concat':
        return model
    if not getattr(v, 'dual_path', False):
        raise ValueError('the extension needs a dual-path adapter (dualpath-res, dualpath-paper or w-adapter)')
    device = next(v.parameters()).device
    Tt = v.num_frames - 8
    resblocks = v.transformer.resblocks

    if lateral != 'none':
        bad = [b for b in blocks if not 1 <= b <= len(resblocks)]
        if bad:
            raise ValueError('blocks must be between 1 and %d, got %s' % (len(resblocks), bad))
        width = resblocks[0].attn.embed_dim
        v.lateral = nn.ModuleDict({str(b): Lateral(width, lateral, bottleneck) for b in blocks}).to(device)
        for b in blocks:
            lat = v.lateral[str(b)]
            # after block b (1-based) has run, replace its output with the output plus the lateral exchange
            resblocks[b - 1].register_forward_hook(lambda module, inp, out, lat=lat: lat(out, Tt))

    if fusion == 'gate':
        dim = v.head.linear1.in_features                  # 2 * 512
        v.fusion_gate = nn.Linear(dim, 2).to(device)
        nn.init.zeros_(v.fusion_gate.weight)
        nn.init.zeros_(v.fusion_gate.bias)

        def gate_input(module, inp):
            x = inp[0]
            gw = 2 * torch.sigmoid(v.fusion_gate(x.float()))   # [B, 2], starts at (1, 1)
            v.last_gate = gw.detach()                            # for inspection: per-video path weights
            half = x.shape[-1] // 2
            return (torch.cat([x[:, :half] * gw[:, :1].to(x.dtype), x[:, half:] * gw[:, 1:].to(x.dtype)], -1),)

        v.head.register_forward_pre_hook(gate_input)
    elif fusion != 'concat':
        raise ValueError(fusion)

    n_new = sum(p.numel() for n, p in model.named_parameters() if n.startswith(('visual.lateral', 'visual.fusion_gate')))
    print('extension: lateral=%s blocks=%s fusion=%s, new trainable parameters: %.3fM'
          % (lateral, list(blocks) if lateral != 'none' else [], fusion, n_new / 1e6))
    return model
