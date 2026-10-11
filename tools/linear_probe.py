"""Linear probe: how much class information does each path's feature hold?

For every training and test video of a split, the temporal feature (512) and the spatial feature (512)
that feed the classifier head are extracted (one clip, centre crop, no augmentation). A linear classifier
is then fitted on the training features and scored on the test features, for the temporal feature alone,
the spatial feature alone, and both together. This is independent of what the model's own head learned.

Two modes:
  default    use the weights in --checkpoint (probes a trained model)
  --frozen   ignore the checkpoint's weights and use pretrained CLIP with all adapters at zero and a skip
             connection in the temporal path, i.e. the frozen backbone applied to the grid. In this mode
             --temporal_pos selects the positional encoding of the temporal path, so encodings can be
             compared without training anything:
                 code       fixed sine/cosine + randomly initialised learnable embedding (as in the code)
                 clip       CLIP's pretrained positional embedding only
                 clip+sin   CLIP's embedding + the sine/cosine encoding multiplied by --sin_scale

The regularisation strength of the probe is chosen on a held-out fifth of the TRAINING features, so the
test videos are not used for any choice.

Usage (from the repository root):
    python tools/linear_probe.py --checkpoint runs/hmdb_s1_res/checkpoint-49.pth
    python tools/linear_probe.py --checkpoint runs/hmdb_s1_res/checkpoint-49.pth --frozen --temporal_pos clip
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from CLIP_custom.clip import clip
from datasets.kinetics import VideoClsDataset
from path_contribution import build_model_input


class Scaled(nn.Module):
    """Multiplies the output of the fixed sine/cosine encoding by a constant."""

    def __init__(self, base, scale):
        super().__init__()
        self.base = base
        self.scale = scale

    def forward(self, x):
        return self.base(x) * self.scale


def make_loader(args, anno, batch_size, num_workers):
    # same settings as the HMDB51 branch of datasets/video_datasets.py, in 'validation' mode (no augmentation)
    dataset = VideoClsDataset(
        anno_path=os.path.join(args.data_path, anno),
        data_path=os.path.join(args.data_path, 'videos'),
        mode='validation',
        clip_len=args.num_frames,
        frame_sample_rate=args.sampling_rate,
        num_segment=1,
        test_num_segment=args.test_num_segment,
        test_num_crop=args.test_num_crop,
        num_crop=1,
        keep_aspect_ratio=True,
        crop_size=args.input_size,
        short_side_size=args.short_side_size,
        new_height=256,
        new_width=320,
        args=args)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False,
                                       num_workers=num_workers, drop_last=False)


@torch.no_grad()
def extract(model, loader, device, name):
    captured = {}
    hook = model.visual.head.register_forward_hook(lambda module, inputs, output: captured.update(x=inputs[0]))
    feats, labels = [], []
    for i, batch in enumerate(loader):
        with torch.autocast('cuda'):
            model.encode_image(build_model_input(batch[0]).to(device))
        feats.append(captured['x'].float())
        labels.append(batch[1].to(device))
        if i % 20 == 0:
            print('  %s: batch %d / %d' % (name, i, len(loader)), flush=True)
    hook.remove()
    return torch.cat(feats), torch.cat(labels)


def fit(x, y, num_classes, l2, steps=1000, lr=1e-2):
    torch.manual_seed(0)
    clf = nn.Linear(x.shape[1], num_classes).to(x.device)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    for _ in range(steps):
        loss = F.cross_entropy(clf(x), y) + l2 * clf.weight.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return clf


def accuracy(clf, x, y):
    with torch.no_grad():
        return (clf(x).argmax(-1) == y).float().mean().item() * 100


def probe(x_train, y_train, x_test, y_test, num_classes):
    mean, std = x_train.mean(0, keepdim=True), x_train.std(0, keepdim=True) + 1e-6
    x_train, x_test = (x_train - mean) / std, (x_test - mean) / std

    # choose the L2 strength on a held-out fifth of the training videos
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(x_train), generator=g).to(x_train.device)
    n_val = len(perm) // 5
    val, fit_idx = perm[:n_val], perm[n_val:]
    best_l2, best_acc = None, -1.0
    for l2 in (1e-5, 1e-4, 1e-3, 1e-2, 1e-1):
        acc = accuracy(fit(x_train[fit_idx], y_train[fit_idx], num_classes, l2), x_train[val], y_train[val])
        if acc > best_acc:
            best_l2, best_acc = l2, acc

    clf = fit(x_train, y_train, num_classes, best_l2)
    return best_l2, accuracy(clf, x_train, y_train), accuracy(clf, x_test, y_test)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, help='also supplies the data path and data settings')
    parser.add_argument('--frozen', action='store_true', help='pretrained CLIP with zero adapters instead of the checkpoint weights')
    parser.add_argument('--temporal_pos', default='code', choices=['code', 'clip', 'clip+sin'])
    parser.add_argument('--sin_scale', default=0.05, type=float)
    parser.add_argument('--batch_size', default=32, type=int)
    parser.add_argument('--num_workers', default=12, type=int)
    opt = parser.parse_args()
    if opt.temporal_pos != 'code' and not opt.frozen:
        parser.error('--temporal_pos other than "code" only makes sense with --frozen')

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device('cuda')

    ckpt = torch.load(opt.checkpoint, map_location='cpu', weights_only=False)
    args = ckpt['args']
    adapter = 'dualpath-res' if opt.frozen else getattr(args, 'adapter', 'w-adapter')
    # a trained checkpoint is rebuilt with the positional encoding it was trained with;
    # in --frozen mode the model starts from the released encoding and --temporal_pos is applied below
    ckpt_pos = 'code' if opt.frozen else getattr(args, 'temporal_pos', 'code')
    model, _ = clip.load('ViT-B/16', device=device, num_classes=args.nb_classes,
                         num_frame=int(args.num_frames / 16) + 8, adapter=adapter,
                         temporal_pos=ckpt_pos, sin_scale=getattr(args, 'sin_scale', 0.05))
    if opt.frozen:
        print('model: pretrained CLIP, adapters at zero (%s), temporal positional encoding: %s' % (adapter, opt.temporal_pos))
    else:
        model.load_state_dict(ckpt['model'])
        print('model: %s (epoch %d, adapter %s, temporal positional encoding: %s)' % (opt.checkpoint, ckpt['epoch'], adapter, ckpt_pos))
    print('data: %s' % args.data_path)

    v = model.visual
    if opt.temporal_pos in ('clip', 'clip+sin'):
        with torch.no_grad():
            v.spatial_positional_embedding.copy_(v.positional_embedding)
        scale = 0.0 if opt.temporal_pos == 'clip' else opt.sin_scale
        v.temporal_positional_embedding = Scaled(v.temporal_positional_embedding, scale)
    model.eval()

    x_train, y_train = extract(model, make_loader(args, 'train.csv', opt.batch_size, opt.num_workers), device, 'train')
    x_test, y_test = extract(model, make_loader(args, 'test.csv', opt.batch_size, opt.num_workers), device, 'test')
    half = x_train.shape[1] // 2

    print('\n%d training videos, %d test videos, chance level %.2f%%' % (len(x_train), len(x_test), 100.0 / args.nb_classes))
    if not opt.frozen:
        with torch.no_grad():
            head_acc = (model.visual.head.float()(x_test).argmax(-1) == y_test).float().mean().item() * 100
        print("model's own head on these test features: %.2f%%" % head_acc)
    print('\nlinear probe')
    print('%-16s %-8s %-12s %s' % ('feature', 'L2', 'train top-1', 'test top-1'))
    for name, sl in (('temporal only', slice(0, half)), ('spatial only', slice(half, None)), ('both', slice(None))):
        l2, train_acc, test_acc = probe(x_train[:, sl], y_train, x_test[:, sl], y_test, args.nb_classes)
        print('%-16s %-8g %-12.2f %.2f' % (name, l2, train_acc, test_acc))


if __name__ == '__main__':
    main()
