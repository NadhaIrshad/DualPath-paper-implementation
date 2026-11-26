"""Extension B: what the temporal path's 4x4 grid is made of (--temporal_input).

    rgb   the frames themselves (released model, the default)
    diff  frame differences: cell t shows scale * (frame t+1 - frame t); the last cell repeats the last difference.
          The temporal path then sees only what changes, and the spatial path keeps the appearance, as in two-stream
          networks. Reversing time flips the sign of every difference, so the direction of a movement is visible.
    mix   frame plus difference: frame t + scale * (frame t+1 - frame t). Keeps the appearance in the grid and
          highlights the moving edges.

Applied to the normalised clip [B, C, T, H, W] before it is tiled into the grid; the spatial path's 8 frames are
taken from the original clip and are unchanged. Used by engine_finetune_clip (training, per-epoch test, final test)
and by tools/temporal_test.py.
"""
import torch

MODES = ('rgb', 'diff', 'mix')


def make_temporal(samples, mode='rgb', scale=2.0):
    if mode == 'rgb':
        return samples
    if mode not in MODES:
        raise ValueError('temporal_input must be one of %s, got %s' % (MODES, mode))
    d = samples[:, :, 1:] - samples[:, :, :-1]
    d = torch.cat([d, d[:, :, -1:]], 2)
    if mode == 'diff':
        return scale * d
    return samples + scale * d


def from_args(samples, args):
    if args is None:
        return samples
    return make_temporal(samples, getattr(args, 'temporal_input', 'rgb'), getattr(args, 'diff_scale', 2.0))
