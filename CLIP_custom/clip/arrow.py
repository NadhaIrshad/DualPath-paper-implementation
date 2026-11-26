"""Extension D: arrow-of-time head. Trains the temporal path to tell whether a clip plays forwards or backwards.

Nothing in model.py is changed. add_arrow() attaches, through a forward pre-hook on the classifier head:
    visual.arrow_head   Linear(512 -> 1) on the temporal feature (the first half of the head input [temporal | spatial])
    visual.arrow_feat   the temporal feature of the last forward pass (set by the hook)

Training (engine_finetune_clip.train_one_epoch, --arrow_weight > 0):
    for a random half of each batch, an extra copy of the video is added whose temporal-path frames are reversed
    (the spatial path gets the same 8 frames as the original, so only the temporal path can see the difference).
    - class loss: on the original videos only, so a reversed clip is never trained as its class
      (otherwise e.g. sitting down played backwards, which looks like standing up, would be labelled "sit",
      teaching the model to ignore direction)
    - arrow loss: binary cross-entropy, label 0 = forwards (originals), 1 = backwards (reversed copies), x arrow_weight
    The batch grows by half, so training takes about 1.5x as long. Testing is unchanged.
With --temporal_input diff/mix the differences are taken after reversing, as for a video played backwards.
"""
import torch.nn as nn


def add_arrow(model):
    v = model.visual
    if not getattr(v, 'dual_path', False):
        raise ValueError('the arrow head needs a dual-path adapter')
    device = next(v.parameters()).device
    dim = v.head.linear1.in_features // 2          # 512: the temporal half of [temporal | spatial]
    v.arrow_head = nn.Linear(dim, 1).to(device)
    v.arrow_feat = None

    def keep_temporal(module, inp):
        v.arrow_feat = inp[0][:, :dim]

    v.head.register_forward_pre_hook(keep_temporal)
    print('extension: arrow-of-time head, new trainable parameters: %d' % sum(p.numel() for p in v.arrow_head.parameters()))
    return model
