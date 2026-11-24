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


def load_clip(path, num_frames=16, sampling_rate=4, size=224, segment=0, num_segments=1, spread_short=False):
    vr = VideoReader(path, ctx=cpu(0))
    n = len(vr)
    span = num_frames * sampling_rate
    if spread_short and n < span:
        # as --temporal_sampling fixed in training: num_frames evenly spaced frames over the whole clip
        idx = np.linspace(0, n - 1, num=num_frames).round().astype(np.int64)
    else:
        if num_segments == 1:
            start = max(0, (n - span) // 2)
        else:
            span = min(span, n)
            start = round(segment * (n - span) / (num_segments - 1)) if n > span else 0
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
    p.add_argument('--classes', default='', help='optional file of class names, one per line')
    p.add_argument('--num_segments', type=int, default=1, help='number of evenly spaced temporal clips to average')
    p.add_argument('--temporal_sampling', default='random_rate', choices=['random_rate', 'fixed'],
                   help="use the same value as in training: with 'fixed', clips shorter than num_frames*sampling_rate "
                        "are sampled as evenly spaced frames instead of being padded with their last frame")
    args = p.parse_args()
    if args.num_segments < 1:
        p.error('--num_segments must be at least 1')

    class_names = None
    if args.classes:
        with open(args.classes, encoding='utf-8') as fh:
            class_names = [line.strip().split(maxsplit=1)[-1] for line in fh if line.strip()]
        if len(class_names) != args.nb_classes:
            raise ValueError('class file contains %d names; expected %d' % (len(class_names), args.nb_classes))

    num_frame = args.num_frames // 16 + 8
    t0 = time.time()
    ck = None
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        ck = ck.get('model', ck.get('module', ck))
    # checkpoints trained with --temporal_loss_weight > 0 also hold the auxiliary temporal head
    has_temporal_head = ck is not None and any(k.startswith('visual.temporal_head.') for k in ck)
    model, _ = clip.load('ViT-B/16', device=args.device, num_classes=args.nb_classes, num_frame=num_frame,
                         adapter=args.adapter, temporal_pos=args.temporal_pos, temporal_head=has_temporal_head)
    if ck is not None:
        print(model.load_state_dict(ck))
    else:
        print('[warn] no --ckpt given: head/adapters are untrained, predictions are random')
    model.eval()
    print(f'model ready in {time.time() - t0:.1f}s, '
          f'params {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M, '
          f'trainable {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M')

    logits_sum = None
    n = fps = 0
    total_dt = 0.0
    for segment in range(args.num_segments):
        frames, n, fps = load_clip(args.video, args.num_frames, args.sampling_rate,
                                   segment=segment, num_segments=args.num_segments,
                                   spread_short=args.temporal_sampling == 'fixed')
        x = to_dualpath(frames.unsqueeze(0)).to(args.device)
        print(f'segment {segment + 1}/{args.num_segments}: clip {tuple(frames.shape)}')
        with torch.no_grad(), torch.autocast('cuda', enabled=args.device.startswith('cuda')):
            t0 = time.time()
            segment_logits = model.encode_image(x).float()
            if args.device.startswith('cuda'):
                torch.cuda.synchronize()
            total_dt += time.time() - t0
        logits_sum = segment_logits if logits_sum is None else logits_sum + segment_logits

    print(f'video: {n} frames @ {fps:.1f} fps')
    logits = logits_sum / args.num_segments
    probs = logits.softmax(-1)[0]
    top = probs.topk(5)
    print(f'logits {tuple(logits.shape)}, total forward {total_dt * 1000:.1f} ms')
    if args.device.startswith('cuda'):
        print(f'peak GPU mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GB')
    for pr, i in zip(top.values.tolist(), top.indices.tolist()):
        name = class_names[i] if class_names is not None else f'class {i}'
        print(f'  {i:3d} {name}: {pr:.4f}')


if __name__ == '__main__':
    main()
