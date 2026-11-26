"""Render an MP4 that shows, step by step, how a trained DualPath model classifies one video.

Every picture and number in the video comes from the real computation. The preprocessing is the one in
infer_video.py, so the prediction matches what infer_video.py prints for the same video and checkpoint.

Scenes:
  1. the input video, and which 16 frames are sampled from it
  2. resize + centre crop of each frame
  3. temporal path input: the 16 frames tiled into a 4x4 grid, resized to one 224x224 image
  4. spatial path input: every 2nd frame at full resolution (8 frames)
  5. the 9 images going through CLIP ViT-B/16 with adapters
  6. where the class token attends, for each image (--attn):
       last     attention of the last block only (often lands on a few background "sink" tokens)
       rollout     attention rollout over all 12 blocks (Abnar & Zuidema, 2020)
       similarity  dot product between each patch's final output and the class token's final output.
                   This is our reading of the unreleased visualisation: the original model.py (commit cc90924)
                   computed bmm(final patch tokens, final class token) for the grid image but could not run
                   (cls_t undefined, 768 vs 512 dimensions). Here both go through ln_post and proj first.
       both        last + rollout
       all         last + rollout + similarity (default)
     A still of each attention scene is also saved next to --out as <out>_attn_<mode>.png.
  7. class-token features -> temporal feature, spatial feature -> 1,024-number head input
  8. classifier head -> top-5 probabilities
  9. the video again, with the prediction

Usage (from the repository root):
    python tools/explain_prediction.py \\
        --video data/hmdb51/videos/brush_hair_0008.avi \\
        --ckpt runs/hmdb_s1_res_clipsin/checkpoint-49.pth \\
        --adapter dualpath-res --temporal_pos clip+sin \\
        --out runs/explain_brush_hair_0008.mp4
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np
import torch
from decord import VideoReader, cpu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import infer_video as iv  # noqa: E402  same preprocessing as infer_video.py; also puts CLIP_custom on the path

W, H, FPS = 1280, 720, 15
BG = (28, 24, 22)           # colours are BGR (OpenCV)
FG = (235, 235, 235)
DIM = (150, 150, 150)
T_COL = (40, 150, 255)      # temporal path: orange
S_COL = (230, 170, 60)      # spatial path: blue
OK_COL = (90, 200, 90)
BAD_COL = (80, 80, 230)
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ----------------------------------------------------------------------------------------------------------
# drawing helpers

def blank():
    return np.full((H, W, 3), BG, np.uint8)


def text(img, s, x, y, scale=0.7, color=FG, thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, cv2.LINE_AA)


def text_right(img, s, x_right, y, scale=0.7, color=FG, thick=1):
    w = cv2.getTextSize(s, FONT, scale, thick)[0][0]
    text(img, s, x_right - w, y, scale, color, thick)


def text_center(img, s, x_mid, y, scale=0.7, color=FG, thick=1):
    w = cv2.getTextSize(s, FONT, scale, thick)[0][0]
    text(img, s, x_mid - w / 2, y, scale, color, thick)


def wrap(s, scale, max_w, thick=1):
    lines, cur = [], ''
    for word in s.split():
        t = (cur + ' ' + word).strip()
        if cur and cv2.getTextSize(t, FONT, scale, thick)[0][0] > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = t
    if cur:
        lines.append(cur)
    return lines


def header(img, step, title, note=''):
    text(img, step, 40, 45, 0.6, DIM)
    text(img, title, 40, 82, 0.95, FG, 2)
    y = H - 72
    for line in wrap(note, 0.6, W - 80)[:3]:
        text(img, line, 40, y, 0.6, DIM)
        y += 27


def paste(img, tile, x, y, w, h, border=None, thick=3, interp=cv2.INTER_AREA):
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    if w <= 0 or h <= 0:
        return
    t = cv2.resize(tile, (w, h), interpolation=interp)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    img[y0:y1, x0:x1] = t[y0 - y:y1 - y, x0 - x:x1 - x]
    if border is not None:
        cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), border, thick)


def fit(w0, h0, box_w, box_h):
    s = min(box_w / w0, box_h / h0)
    return w0 * s, h0 * s


def arrow(img, p0, p1, color=DIM, thick=2):
    cv2.arrowedLine(img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), color, thick, cv2.LINE_AA, tipLength=0.15)


def ease(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


class Writer:
    def __init__(self, path):
        self.vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (W, H))
        if not self.vw.isOpened():
            raise RuntimeError('could not open %s for writing' % path)
        self.frames = 0

    def add(self, img, seconds=None):
        k = 1 if seconds is None else max(1, int(round(seconds * FPS)))
        for _ in range(k):
            self.vw.write(img)
        self.frames += k

    def close(self):
        self.vw.release()


# ----------------------------------------------------------------------------------------------------------
# data and model

def to_bgr(t):
    """Normalised [3, h, w] tensor -> BGR uint8 image (undoes the colour normalisation, for display)."""
    x = t.detach().cpu().float() * iv.STD.view(3, 1, 1) + iv.MEAN.view(3, 1, 1)
    x = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    return np.ascontiguousarray(x[:, :, ::-1])


def run_model(args, clip_t):
    num_frame = args.num_frames // 16 + 8
    model, _ = iv.clip.load('ViT-B/16', device=args.device, num_classes=args.nb_classes, num_frame=num_frame,
                            adapter=args.adapter, temporal_pos=args.temporal_pos)
    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck = ck.get('model', ck.get('module', ck))
    print(model.load_state_dict(ck))
    model.eval()
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

    v = model.visual
    blocks = list(v.transformer.resblocks)
    cap = {'attn_in': [[] for _ in blocks]}
    hooks = [
        # class token of every image after the last block: [9, 768]
        v.ln_post.register_forward_hook(lambda m, i, o: cap.__setitem__('cls', o)),
        # input of the classifier head: [1, 1024] = [temporal | spatial]
        v.head.register_forward_hook(lambda m, i, o: cap.__setitem__('head_in', i[0])),
        # all tokens after the last block: [197, 9, 768] (sequence first)
        v.transformer.register_forward_hook(lambda m, i, o: cap.__setitem__('tokens', o)),
    ]
    # input of every block's attention; each block calls it once per path (temporal: 1 image, then spatial: 8)
    for bi, blk in enumerate(blocks):
        hooks.append(blk.attn.register_forward_hook(lambda m, i, o, bi=bi: cap['attn_in'][bi].append(i[0])))
    x = iv.to_dualpath(clip_t.unsqueeze(0))     # [9, 3, 224, 224]: grid image first, then the 8 frames
    with torch.no_grad(), torch.autocast('cuda', enabled=args.device.startswith('cuda')):
        logits = model.encode_image(x.to(args.device))
    for h in hooks:
        h.remove()

    probs = logits.float().softmax(-1)[0].cpu()
    cls = (cap['cls'].float() @ v.proj.float()).cpu()      # [9, 512] class-token feature of each image
    head_in = cap['head_in'].float().cpu()[0]               # [1024]

    # The attention weights are not returned by the model (need_weights=False), so recompute them from the
    # captured inputs: per block a tensor [9 images, 12 heads, 197 tokens, 197 tokens], grid image first.
    weights = []
    with torch.no_grad():
        for bi, blk in enumerate(blocks):
            ws = []
            for a in cap['attn_in'][bi]:
                a = a.float()
                _, w = blk.attn(a, a, a, need_weights=True, average_attn_weights=False)   # [b, heads, 197, 197]
                ws.append(w.cpu())
            weights.append(torch.cat(ws))
    assert weights[-1].shape[0] == x.shape[0], weights[-1].shape
    maps_last = weights[-1].mean(1)[:, 0, 1:]       # class token -> 196 patches, last block, mean over heads
    maps_roll = attention_rollout(weights, args.head_fusion, args.discard_ratio)

    # similarity map: each patch's final feature (ln_post + proj, the same as the class token gets) dotted with
    # the image's class-token feature -> [9, 196]. A raw dot product, as in the original bmm.
    with torch.no_grad():
        tok = cap['tokens'].float().permute(1, 0, 2)                         # [9, 197, 768]
        patch_feat = v.ln_post(tok[:, 1:, :]).float() @ v.proj.float()      # [9, 196, 512]
        cls_feat = cls.to(patch_feat.device)                                 # [9, 512]
        maps_sim = (patch_feat * cls_feat[:, None, :]).sum(-1).cpu()         # [9, 196]

    # sanity check: the head input is [temporal token | mean of the 8 spatial tokens]
    diff = max((head_in[:512] - cls[0]).abs().max().item(), (head_in[512:] - cls[1:].mean(0)).abs().max().item())
    print('head input vs. class tokens, max difference: %.4f (should be ~0)' % diff)
    return dict(x=x, probs=probs, cls=cls, head_in=head_in, maps_last=maps_last, maps_roll=maps_roll,
                maps_sim=maps_sim, n_total=n_total, n_train=n_train)


def attention_rollout(weights, head_fusion='mean', discard_ratio=0.0):
    """Attention rollout (Abnar & Zuidema, 2020): how much each input patch flows into the final class token.

    weights: list over blocks (first to last) of [images, heads, L, L] attention weights.
    In every block the token update is roughly half attention, half skip connection, so each block's
    attention A (heads fused) is replaced by (A + I) / 2, rows renormalised, and the blocks are multiplied:
        R = A_12' @ ... @ A_1'
    Row 0 of R (the class token), without its own column, is the map over the 196 patches.
    discard_ratio > 0 zeroes that fraction of the weakest attention links in each block first (as in
    jacobgil/vit-explain), which removes background noise; the class token's link to itself is kept.
    """
    n_img, _, L, _ = weights[0].shape
    eye = torch.eye(L)
    R = eye.expand(n_img, L, L).clone()
    for w in weights:
        a = w.mean(1) if head_fusion == 'mean' else w.max(1).values     # [images, L, L]
        if discard_ratio > 0:
            flat = a.reshape(n_img, -1).clone()
            weakest = flat.topk(int(flat.shape[1] * discard_ratio), dim=1, largest=False).indices
            flat.scatter_(1, weakest, 0.0)
            flat[:, 0] = a.reshape(n_img, -1)[:, 0]
            a = flat.reshape(n_img, L, L)
        a = (a + eye) / 2
        a = a / a.sum(-1, keepdim=True)
        R = a @ R
    return R[:, 0, 1:]


def attention_overlay(tile, m):
    g = int(round(math.sqrt(m.numel())))
    a = m.reshape(g, g).numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    a = cv2.resize(a, (tile.shape[1], tile.shape[0]), interpolation=cv2.INTER_CUBIC)
    heat = cv2.applyColorMap((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(tile, 0.5, heat, 0.5, 0)


def feature_strip(vec, lim):
    """1-D feature -> 1-pixel-high colour strip: red = positive, blue = negative, dark = near zero."""
    v = np.clip(vec.numpy() / lim, -1, 1)
    pos, neg = np.clip(v, 0, 1), np.clip(-v, 0, 1)
    img = np.zeros((1, len(v), 3), np.uint8)
    img[0, :, 0] = (40 + 215 * neg).astype(np.uint8)
    img[0, :, 1] = (40 + 60 * (pos + neg)).astype(np.uint8)
    img[0, :, 2] = (40 + 215 * pos).astype(np.uint8)
    return img


def load_classes(path):
    names = {}
    if path and os.path.exists(path):
        for line in open(path):
            parts = line.split()
            if len(parts) == 2:
                names[int(parts[0])] = parts[1]
    return names


# ----------------------------------------------------------------------------------------------------------
# scenes

def scene_title(wr, args, n, fps):
    img = blank()
    text_center(img, 'How DualPath classified', W / 2, 260, 1.2, FG, 2)
    text_center(img, os.path.basename(args.video), W / 2, 320, 1.2, T_COL, 2)
    text_center(img, '%d frames, %.0f fps, %.1f s' % (n, fps, n / fps), W / 2, 380, 0.7, DIM)
    text_center(img, 'checkpoint: %s' % args.ckpt, W / 2, 440, 0.6, DIM)
    text_center(img, 'adapter: %s    temporal positional encoding: %s' % (args.adapter, args.temporal_pos),
                W / 2, 470, 0.6, DIM)
    wr.add(img, 3.0)


def scene_input(wr, raw, raw_idx, n, fps, idx, sampled_raw, args):
    span = args.num_frames * args.sampling_rate
    note = ('The model sees only %d of the %d frames: every %dth frame from the middle %d frames '
            '(frames %d-%d, about %.1f s of the video). The boxes on the right fill in as each one is picked.'
            % (args.num_frames, n, args.sampling_rate, span, idx[0], idx[-1], min(span, n) / fps))
    vx, vy, bw, bh = 40, 110, 720, 440
    vw, vh = fit(raw.shape[2], raw.shape[1], bw, bh)
    cw, ch = 110, 110 * raw.shape[1] / raw.shape[2]
    tx0, tx1, ty = 40, 1240, 590
    to_x = lambda f: tx0 + (tx1 - tx0) * f / max(n - 1, 1)
    for frame, fi in zip(raw, raw_idx):
        img = blank()
        header(img, 'Step 1 of 8', 'The input video', note)
        just = any(fi - (raw_idx[1] - raw_idx[0] if len(raw_idx) > 1 else 1) < s <= fi for s in idx)
        paste(img, frame, vx, vy, vw, vh, border=FG if just else None)
        # 4x4 slots for the sampled frames
        for k, s in enumerate(idx):
            x, y = 800 + (k % 4) * (cw + 6), vy + (k // 4) * (ch + 6)
            if s <= fi:
                paste(img, sampled_raw[k], x, y, cw, ch, border=T_COL, thick=1)
            else:
                cv2.rectangle(img, (int(x), int(y)), (int(x + cw), int(y + ch)), (70, 70, 70), 1)
        # timeline
        cv2.rectangle(img, (tx0, ty), (tx1, ty + 10), (70, 70, 70), -1)
        cv2.rectangle(img, (int(to_x(idx[0])), ty), (int(to_x(idx[-1])), ty + 10), (90, 70, 40), -1)
        for s in idx:
            cv2.line(img, (int(to_x(s)), ty - 6), (int(to_x(s)), ty + 16), T_COL if s <= fi else DIM, 2)
        cv2.circle(img, (int(to_x(fi)), ty + 5), 8, FG, -1)
        text(img, 'frame %d / %d' % (fi, n - 1), tx0, ty + 40, 0.55, DIM)
        wr.add(img)
    wr.add(img, 1.5)


def scene_crop(wr, sampled_raw, crops):
    note = ('Each of the 16 frames is resized so its short side is 224 px, then the centre 224 x 224 square is '
            'kept and the colours are normalised. The parts outside the square are cut off.')
    k = len(crops) // 2
    raw = sampled_raw[k]
    rh, rw = raw.shape[:2]
    vw, vh = fit(rw, rh, 640, 400)
    vx, vy = 40, 120
    side = min(rw, rh)
    sq = ((rw - side) / 2, (rh - side) / 2, side)    # centre square in raw pixel coordinates
    sx = vw / rw
    for f in range(int(2.5 * FPS)):
        t = ease(f / (1.5 * FPS))
        img = blank()
        header(img, 'Step 2 of 8', 'Resize and centre crop', note)
        paste(img, raw, vx, vy, vw, vh)
        x0 = lerp(0, sq[0], t) * sx + vx
        y0 = lerp(0, sq[1], t) * sx + vy
        s_w, s_h = lerp(rw, side, t) * sx, lerp(rh, side, t) * sx
        cv2.rectangle(img, (int(x0), int(y0)), (int(x0 + s_w), int(y0 + s_h)), T_COL, 3)
        if t >= 1:
            arrow(img, (vx + vw + 20, vy + vh / 2), (800, vy + vh / 2))
            paste(img, crops[k], 820, vy + (vh - 300) / 2, 300, 300, border=FG, thick=1)
            text(img, '224 x 224', 820, vy + (vh + 300) / 2 + 28, 0.6, DIM)
        wr.add(img)
    # the 16 crops appear in a row
    for f in range(len(crops) + int(1.5 * FPS)):
        img = blank()
        header(img, 'Step 2 of 8', 'Resize and centre crop', note)
        text(img, 'the 16 frames after cropping:', 32, 450, 0.7, FG)
        for i in range(min(f + 1, len(crops))):
            x, y, s = row_pos(i)       # same place where steps 3 and 4 pick them up
            paste(img, crops[i], x, y, s, s, border=T_COL, thick=1)
            text_center(img, str(i + 1), x + s / 2, y + s + 24, 0.5, DIM)
        wr.add(img)


def row_pos(i):
    return 32 + i * 76, 470, 72


def scene_temporal(wr, crops, grid_img):
    note = ('Temporal path input: all 16 frames tiled into ONE image (896 x 896), then shrunk to 224 x 224, '
            'so each frame is only 56 x 56 px. Detail is lost, but how things change from frame to frame '
            '(the motion) is visible inside a single image.')
    gx, gy, gs = 80, 120, 448
    cell = gs / 4
    for f in range(int(4.5 * FPS)):
        t = ease(f / (1.5 * FPS))
        img = blank()
        header(img, 'Step 3 of 8', 'Temporal path: 16 frames -> one 4 x 4 grid image', note)
        for i, c in enumerate(crops):
            x0, y0, s0 = row_pos(i)
            x1, y1 = gx + (i % 4) * cell, gy + (i // 4) * cell
            x, y, s = lerp(x0, x1, t), lerp(y0, y1, t), lerp(s0, cell, t)
            paste(img, c, x, y, s, s)
            text(img, str(i + 1), x + 4, y + 18, 0.5, FG)
        if t >= 1:
            cv2.rectangle(img, (gx, gy), (gx + gs, gy + gs), T_COL, 2)
            text(img, '4 x 4 grid, 896 x 896 px', gx, gy + gs + 30, 0.6, DIM)
            if f >= int(2.2 * FPS):
                arrow(img, (gx + gs + 25, gy + gs / 2), (gx + gs + 140, gy + gs / 2))
                paste(img, grid_img, 700, gy, gs, gs, border=T_COL, interp=cv2.INTER_NEAREST)
                text(img, 'resized to 224 x 224 (shown enlarged)', 700, gy + gs + 30, 0.6, T_COL)
        wr.add(img)
    wr.add(img, 2.0)


def scene_spatial(wr, crops, spatial_imgs, stride):
    note = ('Spatial path input: every 2nd frame (8 of the 16) at the full 224 x 224 resolution. '
            'These show what the scene and the objects look like, one frame at a time.')
    picked = list(range(0, len(crops), stride))
    tw, gap, ty = 140, 12, 250
    for f in range(int(4.0 * FPS)):
        img = blank()
        header(img, 'Step 4 of 8', 'Spatial path: every 2nd frame at full resolution', note)
        t = ease((f - 1.0 * FPS) / (1.5 * FPS))
        for i, c in enumerate(crops):
            x0, y0, s0 = row_pos(i)
            if i in picked:
                j = picked.index(i)
                x, y, s = lerp(x0, 32 + j * (tw + gap), t), lerp(y0, ty, t), lerp(s0, tw, t)
                paste(img, spatial_imgs[j] if t >= 1 else c, x, y, s, s, border=S_COL, thick=2)
                if t >= 1:
                    text_center(img, 'frame %d' % (i + 1), x + s / 2, y + s + 26, 0.55, S_COL)
            elif t < 1:
                paste(img, (c * (0.35 * (1 - t))).astype(np.uint8), x0, y0, s0, s0)
        wr.add(img)
    wr.add(img, 1.5)


def adapter_text(adapter):
    if adapter == 'dualpath-res':
        return 'serial adapters after attention and MLP, with a skip connection (dualpath-res)'
    if adapter == 'dualpath-paper':
        return 'serial adapters after attention and MLP, Eq. 9 as written (dualpath-paper)'
    return 'adapters of the released code (%s)' % adapter


def scene_model(wr, grid_img, spatial_imgs, res, args):
    note = ('The 9 images go through the same frozen CLIP weights in one batch. Only the adapters differ: the '
            'grid image uses the temporal-path adapters, the 8 frames the spatial-path adapters. '
            'Inside a block, the patches of one image attend to each other; images do not see each other.')
    tiles = [(grid_img, T_COL)] + [(s, S_COL) for s in spatial_imgs]
    for f in range(int(5.0 * FPS)):
        img = blank()
        header(img, 'Step 5 of 8', 'Through the image encoder', note)
        n_show = min(len(tiles), f // 2 + 1)
        for i in range(n_show):
            paste(img, tiles[i][0], 55 + i * 130, 120, 120, 120, border=tiles[i][1], thick=3)
        text(img, 'temporal', 55, 265, 0.55, T_COL)
        text(img, 'spatial (8 frames)', 185, 265, 0.55, S_COL)
        if f >= int(1.2 * FPS):
            arrow(img, (W / 2, 280), (W / 2, 315))
            cv2.rectangle(img, (55, 320), (1225, 500), (90, 90, 90), 2)
            text(img, 'CLIP ViT-B/16: 12 transformer blocks, pretrained weights frozen', 75, 355, 0.7, FG, 2)
            text(img, 'each image -> 196 patches of 16 x 16 px + 1 class token', 75, 390, 0.6, DIM)
            text(img, 'temporal path: ' + adapter_text(args.adapter), 75, 425, 0.6, T_COL)
            text(img, 'spatial path: parallel adapters next to attention and MLP (Eq. 7)', 75, 455, 0.6, S_COL)
            text(img, 'trained: %.2fM of %.1fM weights (adapters, head, positional embeddings, class token)'
                 % (res['n_train'] / 1e6, res['n_total'] / 1e6), 75, 485, 0.55, DIM)
        if f >= int(2.5 * FPS):
            arrow(img, (W / 2, 505), (W / 2, 540))
            text_center(img, 'out: one class token per image = 9 features of 512 numbers', W / 2, 575, 0.7, FG)
        wr.add(img)
    wr.add(img, 2.0)


ATTN_TEXT = {
    'last': ('Where the model looks: last block only',
             'Overlay = where the class token looked in the last block (mean of 12 heads; red = most, scaled per '
             'image). Large ViTs park global information in a few background "sink" tokens, so this often '
             'highlights background rather than the action.'),
    'rollout': ('Where the information comes from: all 12 blocks (attention rollout)',
                'Overlay = attention of all 12 blocks multiplied together (each mixed 50/50 with the skip '
                'connection), traced from the class token back to the input patches. It shows where the '
                'information flowed from, not why the model decided.'),
    'similarity': ('Which patches resemble the whole: patch vs. class token (final features)',
                   'Overlay = dot product of each patch\'s final feature with the image\'s class-token feature '
                   '(red = most similar, scaled per image). Our reading of the authors\' unreleased method, '
                   'reconstructed from a fragment in the original code.'),
}


def scene_attention(wr, grid_img, spatial_imgs, maps, mode, png_path):
    title, note = ATTN_TEXT[mode]
    over =[attention_overlay(grid_img, maps[0])] + [attention_overlay(s, maps[i + 1]) for i, s in enumerate(spatial_imgs)]
    plain = [grid_img] + list(spatial_imgs)
    for f in range(int(5.5 * FPS)):
        t = ease((f - 1.0 * FPS) / (1.0 * FPS))
        img = blank()
        header(img, 'Step 6 of 8', title, note)
        shown = [cv2.addWeighted(p, 1 - t, o, t, 0) for p, o in zip(plain, over)]
        paste(img, shown[0], 40, 120, 400, 400, border=T_COL)
        text(img, 'temporal (grid image)', 40, 550, 0.6, T_COL)
        for j in range(8):
            x, y = 480 + (j % 4) * 190, 120 + (j // 4) * 215
            paste(img, shown[j + 1], x, y, 180, 180, border=S_COL, thick=2)
            text(img, 'frame %d' % (2 * j + 1), x, y + 202, 0.5, S_COL)
        wr.add(img)
    cv2.imwrite(png_path, img)
    print('saved %s' % png_path)


def scene_features(wr, res):
    note = ('Each path is summarised by its class tokens: temporal = the grid image\'s token, spatial = the '
            'average of the 8 frame tokens. Joined, they give the 1,024 numbers the classifier sees. '
            '(red = positive, blue = negative)')
    cls, head_in = res['cls'], res['head_in']
    lim = 3 * cls.std().item()
    strips = [feature_strip(c, lim) for c in cls]
    t_feat, s_feat = feature_strip(head_in[:512], lim), feature_strip(head_in[512:], lim)
    both = feature_strip(head_in, lim)
    x0 = 330
    for f in range(int(6.0 * FPS)):
        img = blank()
        header(img, 'Step 7 of 8', 'From 9 class tokens to one feature vector', note)
        n_show = min(9, f // 2 + 1)
        for i in range(n_show):
            y = 115 + i * 26
            col = T_COL if i == 0 else S_COL
            text_right(img, 'grid image' if i == 0 else 'frame %d' % (2 * i - 1), x0 - 15, y + 15, 0.5, col)
            paste(img, strips[i], x0, y, 512, 18, border=col, thick=1, interp=cv2.INTER_NEAREST)
        text(img, '512 numbers each', x0 + 530, 130, 0.5, DIM)
        if f >= int(2.0 * FPS):
            y = 375
            text(img, 'temporal feature', 40, y - 8, 0.55, T_COL)
            paste(img, t_feat, 40, y, 560, 22, border=T_COL, thick=1, interp=cv2.INTER_NEAREST)
            text(img, 'spatial feature = average of the 8 frames', 680, y - 8, 0.55, S_COL)
            paste(img, s_feat, 680, y, 560, 22, border=S_COL, thick=1, interp=cv2.INTER_NEAREST)
        if f >= int(3.5 * FPS):
            y = 470
            text(img, 'joined: [temporal | spatial] = 1,024 numbers -> classifier head', 40, y - 10, 0.6, FG)
            paste(img, both, 40, y, 1200, 26, border=FG, thick=1, interp=cv2.INTER_NEAREST)
            cv2.line(img, (640, y - 4), (640, y + 30), FG, 2)
        wr.add(img)
    wr.add(img, 1.5)


def scene_head(wr, res, names, true_id):
    probs = res['probs']
    top = probs.topk(5)
    pred = int(top.indices[0])
    pname = names.get(pred, 'class %d' % pred)
    note = 'The head turns the 1,024 numbers into 51 scores, and softmax turns the scores into probabilities. '
    note += 'Top prediction: %s with %.1f%%.' % (pname, 100 * float(top.values[0]))
    if true_id is not None:
        note += ' True class: %s (%s).' % (names.get(true_id, true_id), 'correct' if pred == true_id else 'wrong')
    for f in range(int(4.5 * FPS)):
        t = ease(f / (1.5 * FPS))
        img = blank()
        header(img, 'Step 8 of 8', 'Classifier head -> prediction', note)
        text(img, 'head: Linear 1024 -> 512, GELU, Linear 512 -> 51 classes, softmax', 40, 140, 0.65, DIM)
        text(img, 'top 5 of 51 classes', 40, 200, 0.7, FG, 2)
        for r, (p, c) in enumerate(zip(top.values.tolist(), top.indices.tolist())):
            y = 240 + r * 70
            name = names.get(c, 'class %d' % c)
            label = name + ('  (true class)' if c == true_id else '')
            text_right(img, label, 420, y + 28, 0.65, OK_COL if c == true_id else FG)
            colour = OK_COL if c == true_id else (T_COL if r == 0 else DIM)
            cv2.rectangle(img, (440, y + 6), (int(440 + 700 * p * t), y + 38), colour, -1)
            text(img, '%.1f%%' % (100 * p * t), int(440 + 700 * p * t) + 12, y + 30, 0.65, FG)
        wr.add(img)
    wr.add(img, 2.0)
    return pred


def scene_final(wr, raw, names, pred, true_id, probs):
    pname = names.get(pred, 'class %d' % pred)
    banner = 'Prediction: %s (%.1f%%)' % (pname, 100 * float(probs[pred]))
    if true_id is not None:
        banner += '    true class: %s' % names.get(true_id, true_id)
    colour = OK_COL if true_id is None or pred == true_id else BAD_COL
    vw, vh = fit(raw.shape[2], raw.shape[1], 900, 520)
    for frame in raw:
        img = blank()
        paste(img, frame, (W - vw) / 2, 140, vw, vh)
        cv2.rectangle(img, (0, 40), (W, 110), (45, 40, 38), -1)
        text_center(img, banner, W / 2, 88, 1.0, colour, 2)
        wr.add(img)
    wr.add(img, 2.0)


# ----------------------------------------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--adapter', required=True, choices=['w-adapter', 'dualpath-paper', 'dualpath-res'])
    p.add_argument('--temporal_pos', required=True, choices=['code', 'clip', 'clip+sin'])
    p.add_argument('--out', default='runs/explain.mp4')
    p.add_argument('--classes', default=os.path.join(ROOT, 'data/hmdb51/classes.txt'),
                   help='"<index> <name>" per line; used for class names')
    p.add_argument('--label', default=None,
                   help='true class name; default: the file name without its _NNNN suffix, if that is a class name')
    p.add_argument('--nb_classes', type=int, default=51)
    p.add_argument('--num_frames', type=int, default=16)
    p.add_argument('--sampling_rate', type=int, default=4)
    p.add_argument('--temporal_sampling', default='random_rate', choices=['random_rate', 'fixed'],
                   help="as in training: with 'fixed', videos shorter than num_frames*sampling_rate are spread evenly")
    p.add_argument('--device', default='cuda')
    p.add_argument('--attn', default='all', choices=['last', 'rollout', 'similarity', 'both', 'all'],
                   help='which attention scene(s) to show; both = last + rollout, all = all three')
    p.add_argument('--head_fusion', default='mean', choices=['mean', 'max'], help='rollout: how to combine the 12 heads')
    p.add_argument('--discard_ratio', type=float, default=0.0,
                   help='rollout: fraction of the weakest attention links to drop in each block (e.g. 0.9)')
    args = p.parse_args()
    if args.num_frames != 16:
        p.error('the scenes assume 16 frames (one 4x4 grid)')

    names = load_classes(args.classes)
    by_name = {v: k for k, v in names.items()}
    label = args.label or os.path.splitext(os.path.basename(args.video))[0].rsplit('_', 1)[0]
    true_id = by_name.get(label)

    # the exact model input, as in infer_video.py
    clip_t, n, fps = iv.load_clip(args.video, args.num_frames, args.sampling_rate,
                                 spread_short=args.temporal_sampling == 'fixed')   # [3, 16, 224, 224]
    res = run_model(args, clip_t)
    top = res['probs'].topk(5)
    print('top-5:', ', '.join('%s %.4f' % (names.get(c, c), p_) for p_, c in zip(top.values.tolist(), top.indices.tolist())))

    # frames for display: the raw video (BGR), and the same indices load_clip sampled
    vr = VideoReader(args.video, ctx=cpu(0))
    span = args.num_frames * args.sampling_rate
    start = max(0, (n - span) // 2)
    idx = np.clip(np.arange(start, start + span, args.sampling_rate), 0, n - 1)
    if args.temporal_sampling == 'fixed' and n < span:
        idx = np.linspace(0, n - 1, num=args.num_frames).round().astype(np.int64)
    step = max(1, int(math.ceil(n / 120)))         # play the video back in about 8 s
    raw_idx = list(range(0, n, step))
    raw = np.ascontiguousarray(vr.get_batch(raw_idx).asnumpy()[..., ::-1])
    sampled_raw = np.ascontiguousarray(vr.get_batch(list(idx)).asnumpy()[..., ::-1])

    crops = [to_bgr(clip_t[:, i]) for i in range(clip_t.shape[1])]
    x = res['x']
    grid_img = to_bgr(x[0])
    spatial_imgs = [to_bgr(x[i]) for i in range(1, x.shape[0])]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    wr = Writer(args.out)
    scene_title(wr, args, n, fps)
    scene_input(wr, raw, raw_idx, n, fps, idx, sampled_raw, args)
    scene_crop(wr, sampled_raw, crops)
    scene_temporal(wr, crops, grid_img)
    scene_spatial(wr, crops, spatial_imgs, args.num_frames // 8)
    scene_model(wr, grid_img, spatial_imgs, res, args)
    stem = os.path.splitext(args.out)[0]
    modes = {'both': ['last', 'rollout'], 'all': ['last', 'rollout', 'similarity']}.get(args.attn, [args.attn])
    for mode in modes:
        maps = {'last': res['maps_last'], 'rollout': res['maps_roll'], 'similarity': res['maps_sim']}[mode]
        scene_attention(wr, grid_img, spatial_imgs, maps, mode, '%s_attn_%s.png' % (stem, mode))
    scene_features(wr, res)
    pred = scene_head(wr, res, names, true_id)
    scene_final(wr, raw, names, pred, true_id, res['probs'])
    wr.close()
    print('wrote %s (%.1f s, %d x %d, %d fps)' % (args.out, wr.frames / FPS, W, H, FPS))


if __name__ == '__main__':
    main()
