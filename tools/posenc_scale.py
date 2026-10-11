"""Compare the size of the image content with the size of the positional encodings at the input of each path.

The temporal path adds a fixed sine/cosine encoding plus a learnable embedding to the patch tokens of the
grid image; the spatial path adds CLIP's pretrained positional embedding. If an encoding is much larger
than the patch embeddings, every input looks almost the same to the transformer.

Two tables are printed:
  1. average length (L2 norm) of one token of each kind
  2. after the encodings are added and ln_pre is applied, how much of the variation in the tokens
     comes from the video (between-video std / total std). Near 0 means the input barely depends
     on the video.

Usage (from the repository root):
    python tools/posenc_scale.py --checkpoint runs/hmdb_s1_paperA1/checkpoint-49.pth
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from CLIP_custom.clip import clip
from datasets.video_datasets import build_dataset
from path_contribution import build_model_input


def token_norm(x):
    return x.reshape(-1, x.shape[-1]).norm(dim=1).mean().item()


def video_fraction(h):
    """h: [videos, tokens, dim]. Std across videos at a fixed token position, relative to the std over everything."""
    between = h.std(dim=0).mean().item()
    total = h.reshape(-1, h.shape[-1]).std(dim=0).mean().item()
    return between, total, between / total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--num_videos', default=64, type=int)
    opt = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device('cuda')

    ckpt = torch.load(opt.checkpoint, map_location='cpu', weights_only=False)
    args = ckpt['args']
    adapter = getattr(args, 'adapter', 'w-adapter')
    model, _ = clip.load('ViT-B/16', device=device, num_classes=args.nb_classes,
                         num_frame=int(args.num_frames / 16) + 8, adapter=adapter)
    model.load_state_dict(ckpt['model'])
    model.eval()
    v = model.visual

    dataset, _ = build_dataset(is_train=False, test_mode=False, args=args)
    loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True, num_workers=4)

    grids, frames = [], []
    with torch.no_grad():
        for batch in loader:
            b = batch[0].shape[0]
            x = build_model_input(batch[0]).to(device)             # [b * (Tt + 8), 3, H, W], grids first
            x = x.reshape(b, -1, *x.shape[1:])
            grids.append(x[:, 0])                                  # first grid frameset of each video
            frames.append(x[:, -8])                                # first spatial-path frame of each video
            if sum(len(g) for g in grids) >= opt.num_videos:
                break

        def tokenize(img):
            t = v.conv1(img)
            t = t.reshape(t.shape[0], t.shape[1], -1).permute(0, 2, 1)       # [n, 196, D]
            cls = v.class_embedding + torch.zeros(t.shape[0], 1, t.shape[-1], device=device)
            return torch.cat([cls, t], dim=1)                                # [n, 197, D]

        tok_g, tok_f = tokenize(torch.cat(grids)), tokenize(torch.cat(frames))
        sinus = v.temporal_positional_embedding(tok_g[:, None])[:, 0].float()   # fixed sine/cosine, [n, 197, D]
        learn_t = v.spatial_positional_embedding                               # learnable, temporal path
        clip_pe = v.positional_embedding                                       # CLIP pretrained, spatial path

        print('checkpoint: %s (adapter %s), %d videos' % (opt.checkpoint, adapter, len(tok_g)))
        print('\n1. average length of one token')
        print('%-52s %.3f' % ('patch embedding, grid image', token_norm(tok_g[:, 1:])))
        print('%-52s %.3f' % ('patch embedding, full frame', token_norm(tok_f[:, 1:])))
        print('%-52s %.3f' % ('class token', v.class_embedding.norm().item()))
        print('%-52s %.3f' % ('spatial path: CLIP positional embedding', token_norm(clip_pe[1:])))
        print('%-52s %.3f' % ('temporal path: fixed sine/cosine encoding', token_norm(sinus[:, 1:])))
        print('%-52s %.3f' % ('temporal path: learnable positional embedding', token_norm(learn_t[1:])))

        h_t = v.ln_pre(tok_g + sinus + learn_t)[:, 1:]
        h_s = v.ln_pre(tok_f + clip_pe)[:, 1:]
        h_t_nopos = v.ln_pre(tok_g + clip_pe)[:, 1:]
        print('\n2. patch tokens entering the transformer (after ln_pre)')
        print('%-52s %-10s %-10s %s' % ('', 'between', 'total', 'video share'))
        for name, h in (('spatial path input', h_s),
                        ('temporal path input (as in the code)', h_t),
                        ('grid image with CLIP positional embedding instead', h_t_nopos)):
            print('%-52s %-10.4f %-10.4f %.3f' % ((name,) + video_fraction(h)))


if __name__ == '__main__':
    main()
