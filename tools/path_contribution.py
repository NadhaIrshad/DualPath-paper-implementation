"""Measure how much each path of a trained DualPath model contributes to its predictions.

The classifier head receives [temporal feature (512) | spatial feature (512)] for every video.
This script extracts those features once for the test list (one clip, centre crop, as in the
per-epoch check), then scores the head under five conditions:

    full                 both features as they are
    temporal -> mean     temporal feature replaced by its average over all test videos
    spatial  -> mean     spatial feature replaced by its average over all test videos
    temporal shuffled    temporal feature taken from a different, random video
    spatial  shuffled    spatial feature taken from a different, random video

If accuracy barely changes when the temporal feature is removed or swapped between videos,
the head is not using the temporal path.

Usage (from the repository root):
    python tools/path_contribution.py --checkpoint runs/hmdb_s1_paperA1/checkpoint-49.pth
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from torchvision import transforms

from CLIP_custom.clip import clip
from datasets.video_datasets import build_dataset


def build_model_input(images):
    """Same input construction as engine_finetune_clip.evaluate: grid framesets first, then the 8 spatial frames."""
    batch_size, in_channels, num_frames, frame_size, _ = images.shape
    block_width = 4
    num_temporal_frame = int(num_frames / (block_width ** 2))
    resize = transforms.Resize((frame_size, frame_size))
    spatial_stride = int(num_frames / 8)

    samples_t = images
    samples_s = images[:, :, 0::spatial_stride, :, :]

    samples_t = samples_t.reshape(batch_size, in_channels, num_temporal_frame, block_width, block_width, frame_size, frame_size)
    samples_t = samples_t.permute(0, 1, 2, 3, 5, 4, 6)
    samples_t = samples_t.reshape(batch_size * in_channels * num_temporal_frame, block_width * frame_size, block_width * frame_size)
    samples_t = resize(samples_t).reshape(batch_size, in_channels, num_temporal_frame, frame_size, frame_size)

    images = torch.cat([samples_t, samples_s], dim=2)
    images = images.permute(0, 2, 1, 3, 4)
    return images.reshape(batch_size * (8 + num_temporal_frame), in_channels, frame_size, frame_size)


def top1(head, feats, labels):
    with torch.no_grad():
        return (head(feats).argmax(-1) == labels).float().mean().item() * 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--data_path', default=None, help='split folder; default: the one stored in the checkpoint')
    parser.add_argument('--batch_size', default=16, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--seed', default=0, type=int)
    opt = parser.parse_args()

    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)
    device = torch.device('cuda')

    ckpt = torch.load(opt.checkpoint, map_location='cpu', weights_only=False)
    args = ckpt['args']
    if opt.data_path is not None:
        args.data_path = opt.data_path
    adapter = getattr(args, 'adapter', 'w-adapter')
    print('checkpoint: %s (epoch %d, adapter %s)' % (opt.checkpoint, ckpt['epoch'], adapter))
    print('data: %s' % args.data_path)

    model, _ = clip.load('ViT-B/16', device=device, num_classes=args.nb_classes,
                         num_frame=int(args.num_frames / 16) + 8, adapter=adapter,
                         temporal_pos=getattr(args, 'temporal_pos', 'code'), sin_scale=getattr(args, 'sin_scale', 0.05))
    model.load_state_dict(ckpt['model'])
    model.eval()
    print('temporal positional encoding: %s' % model.visual.temporal_pos)
    if hasattr(model.visual, 'temporal_pos_scale'):
        print('learned sine/cosine scale: %.4f' % model.visual.temporal_pos_scale.item())

    dataset, _ = build_dataset(is_train=False, test_mode=False, args=args)
    loader = torch.utils.data.DataLoader(dataset, batch_size=opt.batch_size, shuffle=False,
                                         num_workers=opt.num_workers, drop_last=False)

    # the head's input is [temporal | spatial]; capture it for every video
    captured = {}
    hook = model.visual.head.register_forward_hook(lambda module, inputs, output: captured.update(x=inputs[0]))
    feats, labels = [], []
    with torch.no_grad():
        for i, batch in enumerate(loader):
            with torch.autocast('cuda'):
                model.encode_image(build_model_input(batch[0]).to(device))
            feats.append(captured['x'].float())
            labels.append(batch[1].to(device))
            if i % 20 == 0:
                print('  batch %d / %d' % (i, len(loader)))
    hook.remove()
    feats, labels = torch.cat(feats), torch.cat(labels)
    head = model.visual.head.float()

    half = feats.shape[1] // 2
    f_t, f_s = feats[:, :half], feats[:, half:]
    perm = torch.randperm(len(feats), device=device)
    conditions = [
        ('full', feats),
        ('temporal -> mean', torch.cat([f_t.mean(0, keepdim=True).expand_as(f_t), f_s], dim=1)),
        ('spatial  -> mean', torch.cat([f_t, f_s.mean(0, keepdim=True).expand_as(f_s)], dim=1)),
        ('temporal shuffled', torch.cat([f_t[perm], f_s], dim=1)),
        ('spatial  shuffled', torch.cat([f_t, f_s[perm]], dim=1)),
    ]

    print('\n%d videos, chance level %.2f%%' % (len(feats), 100.0 / args.nb_classes))
    print('%-20s %s' % ('condition', 'top-1 (%)'))
    for name, f in conditions:
        print('%-20s %.2f' % (name, top1(head, f, labels)))

    # how much each feature varies from video to video; a near-constant feature carries no information
    print('\n%-10s %-12s %s' % ('feature', 'mean norm', 'std across videos (avg over dims)'))
    for name, f in (('temporal', f_t), ('spatial', f_s)):
        print('%-10s %-12.3f %.4f' % (name, f.norm(dim=1).mean().item(), f.std(dim=0).mean().item()))


if __name__ == '__main__':
    main()
