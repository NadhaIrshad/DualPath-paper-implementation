"""Does the model use the order of frames? Test a checkpoint with the temporal path's frames re-ordered.

For every test video, one clip (centre clip, centre crop, as infer_video.py) is classified several times. Only the
16 frames that go into the temporal path's 4x4 grid are changed; the spatial path always gets its usual 8 frames
(every 2nd frame, original order). The spatial path averages its frames, so it cannot see order anyway, and keeping
its input fixed means any change in the result comes from the temporal path alone.

    normal    frames 1..16 in the grid, as in training
    reverse   frames 16..1                       (same frames, time runs backwards)
    shuffle   a random order, fixed per video   (same frames, no order)
    static    the middle frame copied 16 times   (no motion at all; one frame's appearance only)

If the temporal path uses motion, reverse and shuffle lower the accuracy, most of all on classes that differ mainly
by order (--order_classes). If they change nothing, the temporal path classifies from appearance.
"agree" is how often the prediction is the same as with the normal order: a direct measure of order sensitivity.

These are single-view numbers (1 clip x 1 crop), so "normal" is lower than the 6-view final test of the run.

Usage (from the repository root):
    python tools/temporal_test.py --ckpt runs/hmdb_s1_a1/checkpoint-49.pth --adapter dualpath-res \
        --temporal_pos clip+sin --sampling_rate 8 --temporal_sampling fixed
Checkpoints with the extension need the same --lateral/--lateral_blocks/--fusion and --temporal_input/--diff_scale
as in training.
"""
import argparse
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import infer_video as iv  # noqa: E402  same preprocessing as infer_video.py; also puts CLIP_custom on the path
import clip  # noqa: E402
from temporal_input import make_temporal  # noqa: E402

MODES = ['normal', 'reverse', 'shuffle', 'static']
ORDER_CLASSES = 'sit,stand,fall_floor,cartwheel,flic_flac,somersault,handstand'


class Clips(torch.utils.data.Dataset):
    def __init__(self, rows, video_dir, args):
        self.rows, self.video_dir, self.args = rows, video_dir, args

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        name, label = self.rows[i]
        frames, _, _ = iv.load_clip(os.path.join(self.video_dir, name), self.args.num_frames, self.args.sampling_rate,
                                    spread_short=self.args.temporal_sampling == 'fixed')
        return frames, label, i


def grid(images, block_width=4):
    """B C 16 S S -> B C 1 S S: the 16 frames tiled 4x4 and resized to one image, as in infer_video.to_dualpath."""
    B, C, T, S, _ = images.shape
    t = images.reshape(B, C, 1, block_width, block_width, S, S).permute(0, 1, 2, 3, 5, 4, 6)
    t = t.reshape(B * C, 1, block_width * S, block_width * S)
    return F.interpolate(t, size=(S, S), mode='bilinear', align_corners=False).reshape(B, C, 1, S, S)


def model_input(frames, order, temporal_input='rgb', diff_scale=2.0):
    """frames B C 16 S S; order [B, 16] frame indices for the grid. Spatial frames stay 0, 2, ..., 14.
    With --temporal_input diff/mix the differences are taken after re-ordering (as if the video played that way)."""
    B, C, T, S, _ = frames.shape
    idx = order.view(B, 1, T, 1, 1).expand(B, C, T, S, S)
    t = grid(make_temporal(torch.gather(frames, 2, idx), temporal_input, diff_scale))
    s = frames[:, :, 0::T // 8]
    return torch.cat([t, s], 2).permute(0, 2, 1, 3, 4).reshape(B * 9, C, S, S)


def orders(mode, ids, T):
    if mode == 'normal':
        return torch.arange(T).repeat(len(ids), 1)
    if mode == 'reverse':
        return torch.arange(T - 1, -1, -1).repeat(len(ids), 1)
    if mode == 'static':
        return torch.full((len(ids), T), T // 2, dtype=torch.long)
    out = []
    for i in ids.tolist():                       # shuffle: fixed per video, never the identity
        rng = np.random.RandomState(1000 + i)
        p = rng.permutation(T)
        while (p == np.arange(T)).all():
            p = rng.permutation(T)
        out.append(torch.from_numpy(p))
    return torch.stack(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--adapter', required=True, choices=['w-adapter', 'dualpath-paper', 'dualpath-res'])
    p.add_argument('--temporal_pos', required=True, choices=['code', 'clip', 'clip+sin'])
    p.add_argument('--data_path', default=os.path.join(ROOT, 'data/hmdb51/split1'), help='folder with test.csv and videos/')
    p.add_argument('--classes', default=os.path.join(ROOT, 'data/hmdb51/classes.txt'))
    p.add_argument('--nb_classes', type=int, default=51)
    p.add_argument('--num_frames', type=int, default=16)
    p.add_argument('--sampling_rate', type=int, default=4)
    p.add_argument('--temporal_sampling', default='random_rate', choices=['random_rate', 'fixed'],
                   help="as in training: with 'fixed', videos shorter than num_frames*sampling_rate are spread evenly")
    p.add_argument('--order_classes', default=ORDER_CLASSES, help='comma-separated classes reported separately')
    p.add_argument('--lateral', default='none', choices=['none', 't2s', 's2t', 'both'])
    p.add_argument('--lateral_blocks', default='3,6,9')
    p.add_argument('--fusion', default='concat', choices=['concat', 'gate'])
    p.add_argument('--temporal_input', default='rgb', choices=['rgb', 'diff', 'mix'], help='as in training')
    p.add_argument('--diff_scale', type=float, default=2.0, help='as in training')
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--num_workers', type=int, default=8)
    p.add_argument('--limit', type=int, default=0, help='test only the first N videos (quick check)')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.num_frames != 16:
        p.error('the test assumes 16 frames (one 4x4 grid)')

    names = {}
    for line in open(args.classes):
        if line.strip():
            k, v = line.split(maxsplit=1)
            names[int(k)] = v.strip()
    ids_of = {v: k for k, v in names.items()}
    order_ids = {ids_of[c] for c in args.order_classes.split(',') if c in ids_of}
    missing = [c for c in args.order_classes.split(',') if c and c not in ids_of]
    if missing:
        print('[warn] not in the class list, ignored:', missing)

    rows = []
    for line in open(os.path.join(args.data_path, 'test.csv')):
        if line.strip():
            n, l = line.strip().rsplit(',', 1)
            rows.append((n, int(l)))
    if args.limit:
        rows = rows[:args.limit]

    ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    ck = ck.get('model', ck.get('module', ck))
    has_temporal_head = any(k.startswith('visual.temporal_head.') for k in ck)
    model, _ = clip.load('ViT-B/16', device=args.device, num_classes=args.nb_classes, num_frame=9,
                         adapter=args.adapter, temporal_pos=args.temporal_pos, temporal_head=has_temporal_head)
    if args.lateral != 'none' or args.fusion != 'concat':
        from clip.lateral import add_extension
        add_extension(model, lateral=args.lateral, fusion=args.fusion,
                      blocks=[int(b) for b in args.lateral_blocks.split(',') if b.strip()])
    if any(k.startswith('visual.arrow_head.') for k in ck):   # trained with --arrow_weight (extension D)
        from clip.arrow import add_arrow
        add_arrow(model)
    print(model.load_state_dict(ck))
    model.eval()

    loader = torch.utils.data.DataLoader(Clips(rows, os.path.join(args.data_path, 'videos'), args),
                                         batch_size=args.batch_size, num_workers=args.num_workers)
    labels = torch.zeros(len(rows), dtype=torch.long)
    preds = {m: torch.zeros(len(rows), dtype=torch.long) for m in MODES}
    p_true = {m: torch.zeros(len(rows)) for m in MODES}
    done = 0
    for frames, lab, ids in loader:
        labels[ids] = lab
        for m in MODES:
            x = model_input(frames, orders(m, ids, frames.shape[2]), args.temporal_input, args.diff_scale).to(args.device)
            with torch.no_grad(), torch.autocast('cuda', enabled=args.device.startswith('cuda')):
                prob = model.encode_image(x).float().softmax(-1).cpu()
            preds[m][ids] = prob.argmax(-1)
            p_true[m][ids] = prob[torch.arange(len(ids)), lab]
        done += len(ids)
        print('\r%d/%d videos' % (done, len(rows)), end='', flush=True)
    print()

    sel = torch.tensor([l.item() in order_ids for l in labels])
    print('\n%s   (%d test videos, %d in the order classes: %s)' % (args.ckpt, len(rows), int(sel.sum()),
                                                                   ', '.join(names[i] for i in sorted(order_ids))))
    print('%-8s %10s %14s %10s %12s' % ('grid', 'top-1 all', 'top-1 order', 'agree', 'p(true)'))
    for m in MODES:
        ok = (preds[m] == labels).float()
        agree = (preds[m] == preds['normal']).float().mean()
        print('%-8s %9.2f%% %13.2f%% %9.1f%% %12.3f' % (m, 100 * ok.mean(), 100 * ok[sel].mean() if sel.any() else float('nan'),
                                                     100 * agree, p_true[m].mean()))
    print('\nper order class, top-1 (%): ' + '  '.join('%s' % m for m in MODES))
    for c in sorted(order_ids):
        s = labels == c
        if s.any():
            print('  %-12s ' % names[c] + '  '.join('%6.1f' % (100 * (preds[m][s] == c).float().mean()) for m in MODES))


if __name__ == '__main__':
    main()
