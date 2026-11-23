"""Single-video inference for the DualPath CLIP video classifier.

Mirrors the preprocessing in engine_finetune_clip.final_test:
  16 sampled frames -> 1 "temporal" frame (4x4 grid of all 16 frames, resized to 224)
                     + 8 "spatial" frames (every 2nd frame)
  => 9 frames through ViT-B/16 -> concat(mean temporal CLS, mean spatial CLS) -> head.

Usage:
  python infer_video.py --video path.mp4 [--ckpt runs/.../checkpoint-49.pth] [--nb_classes 51]
Without --ckpt the classifier head is randomly initialised, so predictions are meaningless;
it still exercises the full pipeline (decode -> preprocess -> forward) and reports timing.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'CLIP_custom'))
import clip  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1, 1)


def load_clip(path, num_frames=16, sampling_rate=4, size=224):
    vr = VideoReader(path, ctx=cpu(0))
    n = len(vr)
    span = num_frames * sampling_rate
    start = max(0, (n - span) // 2)  # centre clip
    idx = np.clip(np.arange(start, start + span, sampling_rate), 0, n - 1)
    frames = torch.from_numpy(vr.get_batch(idx).asnumpy()).float() / 255.  # T H W C
    frames = frames.permute(3, 0, 1, 2)  # C T H W
    # short-side resize to `size`, then centre crop
    C, T, H, W = frames.shape
    scale = size / min(H, W)
    frames = F.interpolate(frames, size=(round(H * scale), round(W * scale)), mode='bilinear', align_corners=False)
    H, W = frames.shape[-2:]
    top, left = (H - size) // 2, (W - size) // 2
    frames = frames[..., top:top + size, left:left + size]
    frames = (frames - MEAN) / STD
    return frames, n, vr.get_avg_fps()


def to_dualpath(images, block_width=4):
    """images: B C T H W -> (B*(8+Tt)) C H W, same as final_test."""
    B, C, T, S, _ = images.shape
    Tt = T // block_width ** 2
    samples_s = images[:, :, 0::T // 8]
    t = images.reshape(B, C, Tt, block_width, block_width, S, S).permute(0, 1, 2, 3, 5, 4, 6)
    t = t.reshape(B * C * Tt, 1, block_width * S, block_width * S)
    t = F.interpolate(t, size=(S, S), mode='bilinear', align_corners=False).reshape(B, C, Tt, S, S)
    x = torch.cat([t, samples_s], dim=2).permute(0, 2, 1, 3, 4)
    return x.reshape(B * (8 + Tt), C, S, S)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', required=True)
    p.add_argument('--ckpt', default='')
    p.add_argument('--nb_classes', type=int, default=51)
    p.add_argument('--num_frames', type=int, default=16)
    p.add_argument('--sampling_rate', type=int, default=4)
    p.add_argument('--adapter', default='w-adapter', choices=['w-adapter', 'dualpath-paper', 'dualpath-res'])
    p.add_argument('--temporal_pos', default='code', choices=['code', 'clip', 'clip+sin'])
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    num_frame = args.num_frames // 16 + 8
    t0 = time.time()
    model, _ = clip.load('ViT-B/16', device=args.device, num_classes=args.nb_classes, num_frame=num_frame,
                         adapter=args.adapter, temporal_pos=args.temporal_pos)
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu')
        ck = ck.get('model', ck.get('module', ck))
        print(model.load_state_dict(ck))
    else:
        print('[warn] no --ckpt given: head/adapters are untrained, predictions are random')
    model.eval()
    print(f'model ready in {time.time() - t0:.1f}s, '
          f'params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, '
          f'trainable {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M')

    frames, n, fps = load_clip(args.video, args.num_frames, args.sampling_rate)
    print(f'video: {n} frames @ {fps:.1f} fps -> clip {tuple(frames.shape)} (C,T,H,W)')
    x = to_dualpath(frames.unsqueeze(0)).to(args.device)
    print(f'model input: {tuple(x.shape)}  (B*(8 spatial + {num_frame - 8} temporal), C, H, W)')

    with torch.no_grad(), torch.autocast('cuda', enabled=args.device.startswith('cuda')):
        model.encode_image(x)  # warm-up
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        t0 = time.time()
        logits = model.encode_image(x)
        if args.device.startswith('cuda'):
            torch.cuda.synchronize()
        dt = time.time() - t0
    probs = logits.float().softmax(-1)[0]
    top = probs.topk(5)
    print(f'logits {tuple(logits.shape)}, forward {dt * 1000:.1f} ms')
    if args.device.startswith('cuda'):
        print(f'peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
    for pr, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f'  class {i:3d}: {pr:.4f}')


if __name__ == '__main__':
    main()
