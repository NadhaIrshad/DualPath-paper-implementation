"""Paper-style attention figure (like Fig. A1 of the DualPath paper) for one or more videos.

Layout of each figure:
  top     "Attention from TA": the temporal path's 4x4 grid of all 16 frames, with the temporal path's map on top
  bottom  "Attention from SA": the 8 spatial-path frames (every 2nd frame: 1, 3, ..., 15), each with its own map,
          in two rows of 4 under the grid's columns
Frames are drawn at full resolution so they are easy to see; the temporal path itself saw each frame at 56 x 56.

Maps (--attn), computed exactly as in tools/explain_prediction.py:
  last        class-token attention in the last block, mean of 12 heads (the method named in the paper)
  rollout     attention rollout over all 12 blocks
  similarity  dot product of each patch's final feature with the class-token feature (code-fragment reading)
  all         one figure per method (default)

--ta_norm sets how the temporal map is scaled to colours:
  grid  one scale for the whole grid image (default; frames can be compared with each other)
  cell  each frame's cell scaled on its own (every cell uses the full colour range; closer to how Fig. A1 looks,
        but hides which frames get the most attention)
Spatial maps are always scaled per frame.

Usage (from the repository root):
    python tools/attn_figure.py \\
        --video data/hmdb51/videos/climb_0018.avi data/hmdb51/videos/brush_hair_0008.avi \\
        --ckpt runs/hmdb_s1_res_clipsin/checkpoint-49.pth \\
        --adapter dualpath-res --temporal_pos clip+sin \\
        --out_dir runs/attn_fig
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import explain_prediction as ep  # noqa: E402  model, hooks and maps; also imports infer_video (same preprocessing)

iv = ep.iv
WHITE = (255, 255, 255)
INK = (30, 30, 30)
GREY = (110, 110, 110)
FONT = cv2.FONT_HERSHEY_SIMPLEX

METHOD_TEXT = {
    'last': 'last-block [CLS] attention (mean of 12 heads)',
    'rollout': 'attention rollout over all 12 blocks',
    'similarity': 'patch . [CLS] similarity of final features',
}


def norm01(a):
    return (a - a.min()) / (a.max() - a.min() + 1e-8)


def upsample(m, size):
    """[196] map -> size x size float image (bicubic)."""
    g = int(round(m.numel() ** 0.5))
    return cv2.resize(m.reshape(g, g).numpy().astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)


def overlay(img, a):
    """img: BGR uint8; a: same-size float map in [0, 1]."""
    hm = cv2.applyColorMap((np.clip(a, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.5, hm, 0.5, 0)


def put(img, s, x, y, scale=0.55, color=INK, thick=1):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, color, thick, cv2.LINE_AA)


def put_center(img, s, x_mid, y, scale=0.55, color=INK, thick=1):
    w = cv2.getTextSize(s, FONT, scale, thick)[0][0]
    put(img, s, x_mid - w / 2, y, scale, color, thick)


def put_outlined(img, s, x, y, scale=0.45):
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, s, (int(x), int(y)), FONT, scale, WHITE, 1, cv2.LINE_AA)


def make_figure(crops, maps, title, method, ta_norm, cell):
    """crops: 16 BGR frames (224x224); maps: [9, 196] (grid first, then the 8 spatial frames)."""
    pad = 30
    G = 4 * cell
    W = G + 2 * pad
    canvas = np.full((G * 3, W, 3), 255, np.uint8)
    y = pad

    # title
    for line in title:
        put(canvas, line, pad, y + 16, 0.6, INK, 1)
        y += 26
    y += 8

    # --- temporal path: the 16 frames in their 4x4 grid positions, with the grid's map on top
    grid = np.zeros((G, G, 3), np.uint8)
    for i, c in enumerate(crops):
        r, k = divmod(i, 4)
        grid[r * cell:(r + 1) * cell, k * cell:(k + 1) * cell] = cv2.resize(c, (cell, cell), interpolation=cv2.INTER_AREA)
    a = upsample(maps[0], G)
    if ta_norm == 'grid':
        a = norm01(a)
    else:
        for r in range(4):
            for k in range(4):
                blk = a[r * cell:(r + 1) * cell, k * cell:(k + 1) * cell]
                a[r * cell:(r + 1) * cell, k * cell:(k + 1) * cell] = norm01(blk)
    grid = overlay(grid, a)
    for i in range(16):
        r, k = divmod(i, 4)
        put_outlined(grid, str(i + 1), k * cell + 6, r * cell + 20)
    canvas[y:y + G, pad:pad + G] = grid
    y += G + 26
    put_center(canvas, 'Attention from TA (temporal path: all 16 frames in one 4x4 grid image)', W / 2, y, 0.6, INK, 1)
    y += 30

    # --- spatial path: frames 1, 3, ..., 15, each with its own map (scaled per frame)
    for j in range(8):
        r, k = divmod(j, 4)
        tile = cv2.resize(crops[2 * j], (cell, cell), interpolation=cv2.INTER_AREA)
        tile = overlay(tile, norm01(upsample(maps[1 + j], cell)))
        ty = y + r * (cell + 26)
        canvas[ty:ty + cell, pad + k * cell:pad + (k + 1) * cell] = tile
        put_center(canvas, 'Frame %d' % (2 * j + 1), pad + k * cell + cell / 2, ty + cell + 19, 0.55, INK)
    y += 2 * (cell + 26) + 26          # leave room below the last row's "Frame k" labels
    put_center(canvas, 'Attention from SA (spatial path: every 2nd frame, 8 separate images)', W / 2, y, 0.6, INK, 1)
    y += 28

    # footer
    note = ('Map: %s. Red = high, scaled per frame for SA and %s for TA. Frames are shown at full resolution; '
            'the temporal path saw each one at 56 x 56.'
            % (METHOD_TEXT[method], 'over the whole grid' if ta_norm == 'grid' else 'per cell'))
    for line in ep.wrap(note, 0.45, W - 2 * pad):
        put(canvas, line, pad, y, 0.45, GREY)
        y += 20
    return canvas[:y + pad - 10]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video', nargs='+', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--adapter', required=True, choices=['w-adapter', 'dualpath-paper', 'dualpath-res'])
    p.add_argument('--temporal_pos', required=True, choices=['code', 'clip', 'clip+sin'])
    p.add_argument('--attn', default='all', choices=['last', 'rollout', 'similarity', 'all'])
    p.add_argument('--ta_norm', default='grid', choices=['grid', 'cell'])
    p.add_argument('--cell', type=int, default=180, help='display size of one frame, in pixels')
    p.add_argument('--out_dir', default='runs/attn_fig')
    p.add_argument('--classes', default=os.path.join(ep.ROOT, 'data/hmdb51/classes.txt'))
    p.add_argument('--nb_classes', type=int, default=51)
    p.add_argument('--num_frames', type=int, default=16)
    p.add_argument('--sampling_rate', type=int, default=4)
    p.add_argument('--temporal_sampling', default='random_rate', choices=['random_rate', 'fixed'],
                   help="as in training: with 'fixed', videos shorter than num_frames*sampling_rate are spread evenly")
    p.add_argument('--device', default='cuda')
    p.add_argument('--head_fusion', default='mean', choices=['mean', 'max'])
    p.add_argument('--discard_ratio', type=float, default=0.0)
    args = p.parse_args()
    if args.num_frames != 16:
        p.error('the layout assumes 16 frames (one 4x4 grid)')

    os.makedirs(args.out_dir, exist_ok=True)
    names = ep.load_classes(args.classes)
    by_name = {v: k for k, v in names.items()}
    modes = ['last', 'rollout', 'similarity'] if args.attn == 'all' else [args.attn]
    key = {'last': 'maps_last', 'rollout': 'maps_roll', 'similarity': 'maps_sim'}

    for video in args.video:
        clip_t, n, fps = iv.load_clip(video, args.num_frames, args.sampling_rate,
                                     spread_short=args.temporal_sampling == 'fixed')
        res = ep.run_model(args, clip_t)
        crops = [ep.to_bgr(clip_t[:, i]) for i in range(clip_t.shape[1])]

        stem = os.path.splitext(os.path.basename(video))[0]
        pred = int(res['probs'].argmax())
        true_id = by_name.get(stem.rsplit('_', 1)[0])
        title = ['%s   prediction: %s (%.1f%%)%s' % (
            stem, names.get(pred, pred), 100 * float(res['probs'][pred]),
            '' if true_id is None else ('   true: %s' % names.get(true_id, true_id)))]
        for mode in modes:
            fig = make_figure(crops, res[key[mode]], title, mode, args.ta_norm, args.cell)
            path = os.path.join(args.out_dir, '%s_%s_%s.png' % (stem, mode, args.ta_norm))
            cv2.imwrite(path, fig)
            print('saved %s' % path)


if __name__ == '__main__':
    main()
