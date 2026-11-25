"""
DualPath flow in one file -- a condensed, readable version of the DualPath parts of
CLIP_custom/clip/model.py (plus the input preparation from engine_finetune_clip.py).

It is for explanation / code review, not for training: weights are random and the frozen
CLIP checkpoint is not loaded. Run it to see the tensor shapes at every step:

    python dualpath_flow.py

Flow (one video clip of F frames, e.g. F = 16):

  0. INPUT PREP      spatial path : 8 frames sampled from the clip (full 224x224 each)          -> Ts = 8 images
                     temporal path: every 16 frames tiled into a 4x4 grid, resized to 224x224  -> Tt = F/16 images
                     per video the ViT sees [Tt grid images | Ts frames], T = Tt + Ts images
  1. PATCH EMBED     shared frozen conv -> 196 patch tokens + 1 CLS token per image
  2. POSITIONS       spatial : CLIP's pretrained positional embedding (as in pretraining)
                     temporal: learnable grid embedding (+ optional sin/cos frame index)
  3. 12 BLOCKS       same frozen attention/MLP for both paths, different adapters:
                       spatial  (Eq. 7): parallel adapters  h + Attn(LN h) + A_s(LN h)
                       temporal (Eq. 9): serial adapters    h + a + A_t(a),  a = Attn(LN h)
  4. READOUT         CLS token of every image -> ln_post -> proj (D -> 512)
  5. POOL PER PATH   mean over the Tt temporal CLS vectors, mean over the Ts spatial CLS vectors
  6. FUSE + CLASSIFY concat[temporal, spatial] (1024) -> MLP head -> class logits
"""

import math
from collections import OrderedDict

import torch
from torch import nn
from torchvision import transforms

TS = 8           # spatial frames per video (hardcoded in the real code too)
GRID = 4         # temporal grid is GRID x GRID frames = 16 frames per grid image


# ----------------------------------------------------------------------------------------------
# 0. Input preparation (from engine_finetune_clip.py)
# ----------------------------------------------------------------------------------------------

def make_dualpath_input(clip: torch.Tensor) -> torch.Tensor:
    """
    clip: [B, C, F, H, W] video clips (F frames, e.g. 16 or 32).
    returns: [B*(Tt+Ts), C, H, W] -- per video: Tt grid images first, then Ts spatial frames.
    """
    B, C, F, H, W = clip.shape
    Tt = F // (GRID * GRID)                      # one grid image per 16 frames
    stride = F // TS

    # spatial path: 8 evenly spaced frames, untouched
    spatial = clip[:, :, 0::stride]              # [B, C, 8, H, W]

    # temporal path: tile 16 consecutive frames into a 4x4 mosaic (row-major in time),
    # then shrink the (4H x 4W) mosaic back to one H x W image
    t = clip.reshape(B, C, Tt, GRID, GRID, H, W)
    t = t.permute(0, 1, 2, 3, 5, 4, 6)           # [B, C, Tt, row, H, col, W]
    t = t.reshape(B * C * Tt, GRID * H, GRID * W)
    t = transforms.Resize((H, W), antialias=True)(t)
    temporal = t.reshape(B, C, Tt, H, W)         # [B, C, Tt, H, W]

    x = torch.cat([temporal, spatial], dim=2)    # [B, C, Tt+8, H, W]
    return x.permute(0, 2, 1, 3, 4).reshape(B * (Tt + TS), C, H, W)


# ----------------------------------------------------------------------------------------------
# 2a. Temporal positional encoding: fixed sin/cos of the frame index of every grid patch
# ----------------------------------------------------------------------------------------------

class TemporalPositionalEmbedding(nn.Module):
    """
    Each patch token of a grid image is labelled with the index of the frame it lies in
    (1..16 for the first grid, 17..32 for the second, ...); CLS gets 0. The label is turned into
    a D-dim sin/cos vector. Note its norm is sqrt(D/2) (19.6 for D=768) regardless of the index,
    larger than the patch embeddings themselves (PROBLEM 2) -- hence the 'clip+sin' scale.
    """

    def __init__(self, channels):
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (10000 ** (torch.arange(0, channels, 2).float() / channels)))

    def forward(self, x):                        # x: [B, Tt, N, D]; only its shape is used
        B, Tt, N, D = x.shape
        side = int(math.sqrt(N - 1))             # 14 patches per side for ViT-B/16 @ 224
        cell = 16 // GRID                        # label map is 16x16, each frame a 4x4 cell
        labels = torch.arange(1, GRID * GRID * Tt + 1, dtype=torch.float, device=x.device)
        labels = labels.view(Tt, GRID, GRID, 1, 1).expand(Tt, GRID, GRID, cell, cell)
        labels = labels.permute(0, 1, 3, 2, 4).reshape(Tt, 16, 16)
        labels = transforms.Resize((side, side), antialias=True)(labels)    # -> patch grid
        pos = torch.cat([torch.zeros(Tt, 1, device=x.device), labels.reshape(Tt, -1)], dim=1)  # [Tt, N]
        ang = pos.reshape(-1, 1) * self.inv_freq                            # [Tt*N, D/2]
        emb = torch.stack([ang.sin(), ang.cos()], dim=-1).reshape(Tt, N, D)
        return emb.expand(B, -1, -1, -1)                                    # [B, Tt, N, D]


# ----------------------------------------------------------------------------------------------
# Adapter: the only trainable part inside the blocks
# ----------------------------------------------------------------------------------------------

class Adapter(nn.Module):
    """Bottleneck MLP: up(GELU(down(x))). up_proj starts at ZERO -> outputs exactly 0 at init."""

    def __init__(self, d_model, bottleneck=128, dropout=0.1):
        super().__init__()
        self.down = nn.Linear(d_model, bottleneck)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.up = nn.Linear(bottleneck, d_model)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.down.bias)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        return self.up(self.drop(self.act(self.down(x))))


# ----------------------------------------------------------------------------------------------
# 3. One DualPath transformer block
# ----------------------------------------------------------------------------------------------

class DualPathBlock(nn.Module):
    """
    Frozen CLIP block (ln_1, attn, ln_2, mlp) shared by both paths + 4 trainable adapters.

    temporal_skip=True  -> 'dualpath-res'   : h + a + A(a)   (= frozen CLIP at init, the intended flow)
    temporal_skip=False -> 'dualpath-paper' : h + A(a)       (Eq. 9 literally; A=0 at init, so the
                                                              block is the identity -- PROBLEM 1)
    """

    def __init__(self, d_model, n_head, num_frames, temporal_skip=True):
        super().__init__()
        # frozen CLIP weights
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, 4 * d_model)),
            ("gelu", nn.GELU()),
            ("c_proj", nn.Linear(4 * d_model, d_model)),
        ]))
        # trainable adapters: s_ = spatial path, t_ = temporal path
        self.s_adapter_attn = Adapter(d_model)
        self.s_adapter_mlp = Adapter(d_model)
        self.t_adapter_attn = Adapter(d_model)
        self.t_adapter_mlp = Adapter(d_model)
        self.num_frames = num_frames
        self.temporal_skip = temporal_skip

    def attention(self, x):                      # self-attention within each image; x: [N, images, D]
        return self.attn(x, x, x, need_weights=False)[0]

    def forward(self, x):                        # x: [N, B*T, D]
        N, BT, D = x.shape
        T = self.num_frames
        Tt, B = T - TS, BT // T

        # split every video's images into the two paths
        x = x.reshape(N, B, T, D)
        h_t = x[:, :, :Tt].reshape(N, -1, D)     # [N, B*Tt, D] temporal (grid images)
        h_s = x[:, :, Tt:].reshape(N, -1, D)     # [N, B*Ts, D] spatial  (single frames)

        # ---- TEMPORAL path: serial adapters (adapter reads the frozen layer's OUTPUT) ----
        a = self.attention(self.ln_1(h_t))
        z = h_t + (a if self.temporal_skip else 0) + self.t_adapter_attn(a)
        m = self.mlp(self.ln_2(z))
        h_t = z + (m if self.temporal_skip else 0) + self.t_adapter_mlp(m)

        # ---- SPATIAL path: parallel adapters (adapter reads the same INPUT as the frozen layer) ----
        n = self.ln_1(h_s)
        z = h_s + self.attention(n) + self.s_adapter_attn(n)
        n = self.ln_2(z)
        h_s = z + self.mlp(n) + self.s_adapter_mlp(n)

        # re-join in the original order [temporal | spatial] per video
        return torch.cat([h_t.reshape(N, B, Tt, D), h_s.reshape(N, B, TS, D)], dim=2).reshape(N, BT, D)


# ----------------------------------------------------------------------------------------------
# 1-6. The video classifier (VisionTransformer in model.py)
# ----------------------------------------------------------------------------------------------

class DualPathViT(nn.Module):

    def __init__(self, num_class, num_frames, width=768, layers=12, heads=12, patch=16, res=224,
                 output_dim=512, temporal_skip=True, temporal_pos="clip+sin", sin_scale=0.05,
                 temporal_head=False):
        super().__init__()
        n_tok = (res // patch) ** 2 + 1
        scale = width ** -0.5
        self.num_frames = num_frames             # T = Tt + Ts
        self.temporal_pos = temporal_pos

        # frozen CLIP parts
        self.conv1 = nn.Conv2d(3, width, patch, patch, bias=False)
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(n_tok, width))   # CLIP's, spatial path
        self.ln_pre = nn.LayerNorm(width)
        self.blocks = nn.Sequential(*[DualPathBlock(width, heads, num_frames, temporal_skip) for _ in range(layers)])
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

        # temporal-path positions. In model.py this one is (confusingly) named spatial_positional_embedding.
        # 'clip'/'clip+sin': initialised from CLIP's positional embedding (FIX 2); 'code': random.
        self.grid_positional_embedding = nn.Parameter(scale * torch.randn(n_tok, width))
        if temporal_pos != "code":
            with torch.no_grad():
                self.grid_positional_embedding.copy_(self.positional_embedding)
        self.temporal_positional_embedding = TemporalPositionalEmbedding(width)
        if temporal_pos == "clip+sin":
            self.temporal_pos_scale = nn.Parameter(torch.tensor(sin_scale))

        # head on concat[temporal, spatial]; optional auxiliary head on the temporal feature alone
        self.head = nn.Sequential(nn.Linear(2 * output_dim, output_dim), nn.GELU(), nn.Linear(output_dim, num_class))
        self.temporal_head = nn.Linear(output_dim, num_class) if temporal_head else None
        self.temporal_logits = None

    def forward(self, x, verbose=False):         # x: [B*T, 3, H, W]
        def log(name, t):
            if verbose:
                print(f"  {name:<38} {tuple(t.shape)}")

        T = self.num_frames
        Tt = T - TS
        log("input images [B*T, C, H, W]", x)

        # 1. patch embedding + CLS token (shared, frozen)
        x = self.conv1(x).flatten(2).transpose(1, 2)                          # [B*T, 196, D]
        cls = self.class_embedding.expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], dim=1)                                        # [B*T, 197, D]
        log("1. patch tokens + CLS [B*T, N, D]", x)

        # 2. positional embeddings, different per path
        BT, N, D = x.shape
        x = x.reshape(BT // T, T, N, D)
        x_t, x_s = x[:, :Tt], x[:, Tt:]
        x_s = x_s + self.positional_embedding                                 # spatial: CLIP's own
        x_t = x_t + self.grid_positional_embedding                            # temporal: grid embedding
        if self.temporal_pos == "code":
            x_t = x_t + self.temporal_positional_embedding(x_t)               # full-size sin/cos
        elif self.temporal_pos == "clip+sin":
            x_t = x_t + self.temporal_pos_scale * self.temporal_positional_embedding(x_t)
        x = torch.cat([x_t, x_s], dim=1).reshape(BT, N, D)
        log("2. + positional embeddings", x)

        # 3. transformer: both paths go through every block together, split inside each block
        x = self.ln_pre(x).permute(1, 0, 2)                                   # [N, B*T, D]
        x = self.blocks(x).permute(1, 0, 2)                                   # [B*T, N, D]
        log("3. after DualPath blocks", x)

        # 4. CLS readout + projection
        x = self.ln_post(x[:, 0]) @ self.proj                                 # [B*T, 512]
        log("4. CLS @ proj [B*T, out]", x)

        # 5. average per path
        x = x.reshape(-1, T, x.shape[-1])
        f_t = x[:, :Tt].mean(1)                                               # [B, 512] temporal feature
        f_s = x[:, Tt:].mean(1)                                               # [B, 512] spatial feature
        log("5. temporal feature [B, out]", f_t)
        log("5. spatial feature  [B, out]", f_s)
        self.temporal_logits = self.temporal_head(f_t) if self.temporal_head is not None and self.training else None

        # 6. fuse + classify
        out = self.head(torch.cat([f_t, f_s], dim=-1))                        # [B, num_class]
        log("6. logits [B, num_class]", out)
        return out


def freeze_like_build_model(model: DualPathViT):
    """Train only adapters, heads, CLS token and positional embeddings (as build_model does)."""
    trainable = ("adapter", "head", "class_embedding", "positional_embedding", "temporal_pos_scale")
    for name, p in model.named_parameters():
        p.requires_grad = any(k in name for k in trainable)


# ----------------------------------------------------------------------------------------------
# Demo: shapes + PROBLEM 1 check (small model so it runs fast on CPU)
# ----------------------------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    B, F, num_class = 2, 16, 51                  # 2 videos of 16 frames -> Tt = 1, Ts = 8, T = 9
    clip = torch.randn(B, 3, F, 224, 224)

    x = make_dualpath_input(clip)
    T = x.shape[0] // B
    print(f"0. input prep: clip {tuple(clip.shape)} -> {tuple(x.shape)}  (Tt={T - TS} grid + Ts={TS} frames per video)")

    small = dict(width=64, layers=2, heads=4, output_dim=32)
    model = DualPathViT(num_class, num_frames=T, temporal_skip=True, **small).eval()
    freeze_like_build_model(model)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"\ndualpath-res forward (trainable {n_train:,} / {n_all:,} params):")
    with torch.no_grad():
        model(x, verbose=True)

    # PROBLEM 1: with Eq. 9 taken literally the temporal blocks are the identity at init, so the
    # temporal feature is identical for every video; with the skip it depends on the input.
    print("\ntemporal feature differs between the 2 videos at init?")
    for skip, name in [(False, "dualpath-paper"), (True, "dualpath-res")]:
        torch.manual_seed(0)
        m = DualPathViT(num_class, num_frames=T, temporal_skip=skip, temporal_pos="clip", **small).eval()
        feats = {}
        m.blocks.register_forward_hook(lambda mod, i, o: feats.update(cls=o[0]))   # CLS tokens [B*T, D]
        with torch.no_grad():
            m(x)
        cls_t = feats["cls"].reshape(B, T, -1)[:, 0]                          # temporal CLS of each video
        print(f"  {name:<15} {not torch.allclose(cls_t[0], cls_t[1])}")
