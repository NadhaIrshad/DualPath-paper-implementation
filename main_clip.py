# --------------------------------------------------------
# References:
# MAE: https://github.com/facebookresearch/mae
# DeiT: https://github.com/facebookresearch/deit
# MoCo v3: https://github.com/facebookresearch/moco-v3
# --------------------------------------------------------

# python -m torch.distributed.launch --nproc_per_node=3 --use_env main_clip.py --blr 0.03 --data_set 'HMDB51' --batch_size 32 --epochs 50
# python -m torch.distributed.launch --nproc_per_node=2 --use_env main_clip.py --blr 0.00035 --data_set 'SSV2' --batch_size 43 --epochs 60 --data_path '../Dataset/01_SSv2' --resume './output_dir/checkpoint-40.pth'
# python -m torch.distributed.launch --nproc_per_node=3 --use_env main_clip.py --blr 0.0007 --data_set 'Diving48' --batch_size 43 --epochs 50 --resume './output_dir/checkpoint-40.pth'
# python -m torch.distributed.launch --nproc_per_node=2 --use_env main_clip.py --blr 0.0005 --data_set 'SSV2' --batch_size 43 --epochs 60 --data_path '../Dataset/01_SSv2' --output_dir './output_dir_SSv2' --resume './output_dir_SSv2/checkpoint-10.pth'

import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path
from collections import OrderedDict
from easydict import EasyDict
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from datasets.video_datasets import build_dataset
from datasets.kinetics import build_training_dataset

# assert timm.__version__ == "0.3.2" # version check
from timm.models.layers import trunc_normal_
from timm.models import create_model
import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler


from engine_finetune_clip import train_one_epoch, evaluate
from engine_finetune_clip import merge, final_test
from CLIP_custom.clip import clip as clip

def convert_weights(model: nn.Module):
    """Convert applicable model parameters to fp16"""

    def _convert_weights_to_fp16(l):
        if isinstance(l, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            l.weight.data = l.weight.data.half()
            if l.bias is not None:
                l.bias.data = l.bias.data.half()

        if isinstance(l, nn.MultiheadAttention):
            for attr in [*[f"{s}_proj_weight" for s in ["in", "q", "k", "v"]], "in_proj_bias", "bias_k", "bias_v"]:
                tensor = getattr(l, attr)
                if tensor is not None:
                    tensor.data = tensor.data.half()

        for name in ["text_projection", "proj"]:
            if hasattr(l, name):
                attr = getattr(l, name)
                if attr is not None:
                    attr.data = attr.data.half()

    model.apply(_convert_weights_to_fp16)


def construct_optimizer(model, args):
    # Batchnorm parameters.
    bn_params = []
    # Non-batchnorm parameters.
    non_bn_parameters = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if "bn" in name:
                bn_params.append(p)
            else:
                non_bn_parameters.append(p)
    optim_params = [
        {"params": bn_params, "weight_decay": 0.},
        {"params": non_bn_parameters, "weight_decay": args.weight_decay},
    ]
    return torch.optim.AdamW(
        optim_params,
        lr=args.lr, weight_decay=args.weight_decay,
    )


def get_args_parser():
    parser = argparse.ArgumentParser('AdaptFormer fine-tuning for action recognition', add_help=False)
    parser.add_argument('--batch_size', default=512, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='vit_base_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')
    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=5e-2,
                        help='weight decay (default: 0 for linear probe following MoCo v1)')
    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=0.1, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')

    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=3, metavar='N',
                        help='epochs to warmup LR')

    # * Finetuning params
    parser.add_argument('--finetune', default='./pre_checkpoint/mae_pretrain_vit_b.pth',
                        help='finetune from checkpoint')
    parser.add_argument('--global_pool', action='store_true')
    parser.set_defaults(global_pool=False)
    parser.add_argument('--cls_token', action='store_false', dest='global_pool',
                        help='Use class token instead of global pool for classification')

    # Dataset parameters
    parser.add_argument('--data_path', default='../../Dataset/02_Diving48', type=str,
                        help='dataset path')
    parser.add_argument('--nb_classes', default=174, type=int,
                        help='number of the classification types')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default=None,
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true',
                        help='Perform evaluation only')
    parser.add_argument('--dist_eval', action='store_true', default=True,
                        help='Enabling distributed evaluation (recommended during training for faster monitor')
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--distributed', default=True)
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    # custom parameters
    parser.add_argument('--linprob', default=False)
    parser.add_argument('--tubelet_size', type=int, default=2)
    parser.add_argument('--drop', type=float, default=0.0, metavar='PCT',
                        help='Dropout rate (default: 0.)')
    parser.add_argument('--attn_drop_rate', type=float, default=0.0, metavar='PCT',
                        help='Attention dropout rate (default: 0.)')
    parser.add_argument('--drop_path', type=float, default=0.0, metavar='PCT',
                        help='No drop path for linear probe')
    parser.add_argument('--use_mean_pooling', default=True)
    parser.add_argument('--init_scale', default=0.001, type=float)

    # video data parameters
    parser.add_argument('--data_set', default='HMDB51',
                        choices=['SSV2', 'HMDB51', 'Diving48', 'image_folder', 'K400', 'K700'],
                        type=str, help='dataset')
    parser.add_argument('--num_segments', type=int, default=1)
    parser.add_argument('--num_frames', type=int, default=16)
    parser.add_argument('--sampling_rate', type=int, default=4)
    parser.add_argument('--num_sample', type=int, default=1,
                        help='Repeated_aug (default: 1)')
    parser.add_argument('--crop_pct', type=float, default=None)
    parser.add_argument('--short_side_size', type=int, default=224)
    parser.add_argument('--test_num_segment', type=int, default=3)
    parser.add_argument('--test_num_crop', type=int, default=1)
    parser.add_argument('--input_size', default=224, type=int, help='videos input size')
    parser.add_argument('--reprob', default=None, type=float,
                        help='random erase probability; default: the dataset\'s own value set in main() '
                             '(HMDB51 0.5, Diving48 0, SSV2 0.1, K400 0). Pass 0 to switch erasing off.')
    parser.add_argument('--remode', default='pixel', type=str, help='random erase mode')
    parser.add_argument('--recount', default=56, type=int, help='maximum block size of erased region')
    parser.add_argument('--aa', default='rand', type=str, help='random augmentation type')
    parser.add_argument('--train_interpolation', default='bilinear', type=str, help='random augmentation interpolation')
    # AdaptFormer related parameters
    parser.add_argument('--ffn_adapt', default=False, action='store_true', help='whether activate AdaptFormer')
    parser.add_argument('--ffn_num', default=64, type=int, help='bottleneck middle dimension')
    parser.add_argument('--vpt', default=False, action='store_true', help='whether activate VPT')
    parser.add_argument('--vpt_num', default=8, type=int, help='number of VPT prompts')
    parser.add_argument('--protune', default=False, help='whether activate Pro-Tuning')
    parser.add_argument('--fulltune', default=False, action='store_true', help='full finetune model')
    parser.add_argument('--save_freq', default=25, type=int, help='save a checkpoint every N epochs and at the end')
    parser.add_argument('--adapter', default='w-adapter', choices=['w-adapter', 'dualpath-paper', 'dualpath-res'],
                        help="'w-adapter': released code (5 adapters per block, bottleneck 192); "
                             "'dualpath-paper': paper Eq. 7/9 (4 adapters per block, bottleneck 128); "
                             "'dualpath-res': as 'dualpath-paper', with a skip connection around the temporal-path adapters")
    parser.add_argument('--temporal_pos', default='code', choices=['code', 'clip', 'clip+sin'],
                        help="positional encoding of the temporal path. 'code': released code (full-size sine/cosine + "
                             "randomly initialised learnable embedding); 'clip': learnable embedding initialised from CLIP's; "
                             "'clip+sin': as 'clip', plus the sine/cosine times a learnable scale")
    parser.add_argument('--sin_scale', default=0.05, type=float,
                        help="starting value of the learnable sine/cosine scale for --temporal_pos clip+sin")
    # extension A (CLIP_custom/clip/lateral.py); the defaults attach nothing, so the model is the baseline
    parser.add_argument('--lateral', default='none', choices=['none', 't2s', 's2t', 'both'],
                        help="cross-path lateral connections: temporal->spatial, spatial->temporal or both")
    parser.add_argument('--lateral_blocks', default='3,6,9', type=str,
                        help="comma-separated blocks (1-12) after which the lateral connections run. After block 12 only "
                             "the [CLS] part has an effect, because the patch tokens are not used after the last block")
    # extension B (temporal_input.py): what the temporal path's grid is made of
    parser.add_argument('--temporal_input', default='rgb', choices=['rgb', 'diff', 'mix'],
                        help="rgb: frames (released model); diff: frame differences; mix: frame + difference")
    parser.add_argument('--diff_scale', default=2.0, type=float, help='multiplier of the frame differences')
    # extension D (CLIP_custom/clip/arrow.py): arrow-of-time head on the temporal feature
    parser.add_argument('--arrow_weight', default=0.0, type=float,
                        help='>0 adds reversed copies of half of each batch and a forwards/backwards loss with this weight')
    parser.add_argument('--fusion', default='concat', choices=['concat', 'gate'],
                        help="'concat': released [temporal | spatial] head input; 'gate': learned per-video path weights")
    parser.add_argument('--temporal_loss_weight', default=0.0, type=float,
                        help="weight of an extra loss from a classifier on the temporal-path feature alone, so that the "
                             "temporal path has to be discriminative by itself (0 = off, as before). 0.5 is a sensible start")
    parser.add_argument('--temporal_sampling', default='random_rate', choices=['random_rate', 'fixed'],
                        help="'random_rate': training picks the frame gap at random from {1,2,4,8} for every video, and "
                             "clips shorter than num_frames*sampling_rate are padded with their last frame (as before). "
                             "'fixed': training uses --sampling_rate, so the speed of the motion is kept, and short clips "
                             "are sampled as num_frames evenly spaced frames over the whole clip in train, val and test")
    parser.add_argument('--inception', default=False, action='store_true', help='whether use INCPETION mean and std'
                                                                                '(for Jx provided IN-21K pretrain')

    return parser

class LabelSmoothLoss(torch.nn.Module):

    def __init__(self, smoothing=0.2):
        super(LabelSmoothLoss, self).__init__()
        self.smoothing = smoothing

    def forward(self, input, target):
        log_prob = F.log_softmax(input, dim=-1)
        weight = input.new_ones(input.size()) * \
            self.smoothing / (input.size(-1) - 1.)
        weight.scatter_(-1, target.unsqueeze(-1), (1. - self.smoothing))
        loss = (-weight * log_prob).sum(dim=-1).mean()
        return loss


def main(args):
    # Entry point for training and testing. The steps, in order:
    #   STEP 1  read the settings (get_args_parser, called at the bottom of this file)
    #   STEP 2  per-dataset overrides (class count, random erasing, test views)
    #   STEP 3  build the train / val / test datasets      -> datasets/video_datasets.py, datasets/kinetics.py
    #   STEP 4  build the data loaders
    #   STEP 5  build the model (+ optional extensions)    -> CLIP_custom/clip/clip.py, model.py, lateral.py, arrow.py
    #   STEP 6  learning rate and effective batch size
    #   STEP 7  optimizer and loss
    #   STEP 8  resume from a checkpoint (and --eval: test only, then stop)
    #   STEP 9  epoch loop: train, save, per-epoch test     -> engine_finetune_clip.train_one_epoch / evaluate
    #   STEP 10 final 6-view test and merge (the reported number) -> engine_finetune_clip.final_test / merge
    if args.log_dir is None:
        args.log_dir = args.output_dir
    misc.init_distributed_mode(args)
    print('here')

    print('job dir: {}'.format(os.path.dirname(os.path.realpath(__file__))))
    print("{}".format(args).replace(', ', ',\n'))

    device = torch.device(args.device)

    # fix the seed for reproducibility
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)

    cudnn.benchmark = True

    # ---------------------------------------------------------------------------------------------------
    # STEP 2: per-dataset overrides. These run AFTER the settings are printed above, so the final values
    # are printed again at the end of this step. The random-erase probability is the dataset's own value
    # unless --reprob was given (before 2026-11-26 it was always overwritten, so --reprob had no effect).
    # ---------------------------------------------------------------------------------------------------
    reprob_given = args.reprob is not None
    if args.data_set == 'SSV2':
        args.nb_classes = 174
        dataset_reprob = 0.1
        args.test_num_segment = 1
        args.test_num_crop = 3
    elif args.data_set == 'K400':
        args.nb_classes = 400
        dataset_reprob = 0.0
        args.test_num_segment = 3
        args.test_num_crop = 1
    elif args.data_set == 'HMDB51':
        args.nb_classes = 51
        dataset_reprob = 0.5
    elif args.data_set == 'Diving48':
        args.nb_classes = 48
        # paper Table A1 for Diving-48: no random erasing, 1 x 1 test views
        # (the released code had reprob 0.1 and 3 test segments)
        dataset_reprob = 0.0
        args.test_num_segment = 1
        args.test_num_crop = 1
    else:
        raise ValueError(args.data_set)
    if not reprob_given:
        args.reprob = dataset_reprob
    print('settings after the dataset overrides: nb_classes=%d, reprob=%s (%s), recount=%d, remode=%s, '
          'test views=%d x %d' % (args.nb_classes, args.reprob, 'from --reprob' if reprob_given else 'dataset default',
                                  args.recount, args.remode, args.test_num_segment, args.test_num_crop))

    # ---------------------------------------------------------------------------------------------------
    # STEP 3: datasets.
    #   train  random clip + augmentation per video (frame gap: --sampling_rate / --temporal_sampling)
    #   val    one clip per video, centre crop, used for the per-epoch test (single view)
    #   test   every video repeated test_num_segment x test_num_crop times (HMDB51: 2 x 3 = 6 views)
    # For HMDB51 and Diving-48, val and test are the same videos (there is no separate validation set).
    # ---------------------------------------------------------------------------------------------------
    dataset_train, _ = build_dataset(is_train=True, test_mode=False, args=args)
    dataset_val, _ = build_dataset(is_train=False, test_mode=False, args=args)
    dataset_test, _ = build_dataset(is_train=False, test_mode=True, args=args)


    if True:  # args.distributed:
        print("Distributed On!!!!!!!!!!!")
        num_tasks = misc.get_world_size()
        global_rank = misc.get_rank()
        sampler_train = torch.utils.data.DistributedSampler(
            dataset_train, num_replicas=num_tasks, rank=global_rank, shuffle=True
        )
        print("Sampler_train = %s" % str(sampler_train))
        if args.dist_eval:
            if len(dataset_val) % num_tasks != 0:
                print('Warning: Enabling distributed evaluation with an eval dataset not divisible by process number. '
                      'This will slightly alter validation results as extra duplicate entries are added to achieve '
                      'equal num of samples per-process.')
            sampler_val = torch.utils.data.DistributedSampler(
                dataset_val, num_replicas=num_tasks, rank=global_rank, shuffle=True)  # shuffle=True to reduce monitor bias
            sampler_test = torch.utils.data.DistributedSampler(
                dataset_test, num_replicas=num_tasks, rank=global_rank, shuffle=False)
        else:
            sampler_val = torch.utils.data.SequentialSampler(dataset_val)
            sampler_test = torch.utils.data.SequentialSampler(dataset_test)

    if global_rank == 0 and args.log_dir is not None and not args.eval:
        os.makedirs(args.log_dir, exist_ok=True)
        log_writer = SummaryWriter(log_dir=args.log_dir)
    else:
        log_writer = None

    # ---------------------------------------------------------------------------------------------------
    # STEP 4: data loaders. Each batch holds --batch_size videos of shape [C, 16 frames, 224, 224];
    # the engine turns each video into 1 grid image + 8 frames (9 images) before the model.
    # ---------------------------------------------------------------------------------------------------
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )

    data_loader_val = torch.utils.data.DataLoader(
        dataset_val, sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    data_loader_test = torch.utils.data.DataLoader(
        dataset_test, sampler=sampler_test,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=False
    )

    # ---------------------------------------------------------------------------------------------------
    # STEP 5: model. CLIP ViT-B/16 with DualPath adapters (--adapter, --temporal_pos).
    # num_frame = 16/16 grid image + 8 spatial frames = 9 images per video.
    # clip.load also freezes every pretrained CLIP weight (model.py, end of build_model): only adapters,
    # the head, the class token, the positional embeddings and temporal_pos_scale are trained.
    # Extensions are attached afterwards through hooks, so model.py itself is unchanged by them.
    # (tuning_config below belongs to other adapter methods (AdaptFormer, VPT) and is not used by DualPath.)
    # ---------------------------------------------------------------------------------------------------
    tuning_config = EasyDict(
        # AdaptFormer
        ffn_adapt=args.ffn_adapt,
        ffn_option="parallel",
        ffn_adapter_layernorm_option="none",
        ffn_adapter_init_option="lora",
        ffn_adapter_scalar="0.1",
        ffn_num=args.ffn_num,
        d_model=768,
        # VPT related
        vpt_on=args.vpt,
        vpt_num=args.vpt_num,
        protune=args.protune,
    )

    num_frame = int(args.num_frames / 16) + 8
    model, preprocess = clip.load("ViT-B/16", device=device, num_classes=args.nb_classes, num_frame=num_frame, adapter=args.adapter,
                                  temporal_pos=args.temporal_pos, sin_scale=args.sin_scale,
                                  temporal_head=args.temporal_loss_weight > 0)
    if args.lateral != 'none' or args.fusion != 'concat':
        from CLIP_custom.clip.lateral import add_extension
        add_extension(model, lateral=args.lateral, fusion=args.fusion,
                      blocks=[int(b) for b in args.lateral_blocks.split(',') if b.strip()])
    if args.arrow_weight > 0:
        from CLIP_custom.clip.arrow import add_arrow
        add_arrow(model)

    if args.fulltune:
        for name, p in model.named_parameters():
            if name.startswith('visual.'):
                p.requires_grad = True

    # if args.fulltune:
    #     for name, p in model.named_parameters():
    #         if name.startswith('visual.'):
    #             p.requires_grad = True
    # elif not args.fulltune:
    #     for _, p in model.named_parameters():
    #         p.requires_grad = False
    # model.head = torch.nn.Sequential(torch.nn.BatchNorm1d(model.head.in_features, affine=False, eps=1e-6), model.head)

    model_without_ddp = model
    n_model_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_parameters = n_model_parameters #+ n_head_parameters

    print('number of whole params (M): %.2f' % (n_parameters / 1.e6))

    # ---------------------------------------------------------------------------------------------------
    # STEP 6: learning rate. Effective batch = batch_size x accum_iter x GPUs (ours: 16 x 8 x 1 = 128).
    # --lr is used as given; without it, lr = blr x effective batch / 256.
    # The schedule (linear warmup, then cosine decay to min_lr) is applied every step in
    # engine_finetune_clip.train_one_epoch via util/lr_sched.py.
    # ---------------------------------------------------------------------------------------------------
    eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()

    if args.lr is None:  # only base_lr is specified
        args.lr = args.blr * eff_batch_size / 256

    print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
    print("actual lr: %.2e" % args.lr)

    print("accumulate grad iterations: %d" % args.accum_iter)
    print("effective batch size: %d" % eff_batch_size)

    if args.distributed:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # ---------------------------------------------------------------------------------------------------
    # STEP 7: optimizer and loss. AdamW over the trainable parameters only, with --weight_decay.
    # Plain cross-entropy (LabelSmoothLoss above is defined but not used). Extra losses (temporal
    # auxiliary loss, arrow loss) are added inside train_one_epoch.
    # ---------------------------------------------------------------------------------------------------
    optimizer = construct_optimizer(model_without_ddp, args)
    print(optimizer)
    loss_scaler = NativeScaler()

    criterion = torch.nn.CrossEntropyLoss()

    print("criterion = %s" % str(criterion))

    # ---------------------------------------------------------------------------------------------------
    # STEP 8: resume. --resume loads a checkpoint (model, optimizer, epoch). With --eval, only the final
    # test (STEP 10) is run on that checkpoint, then the script stops.
    # ---------------------------------------------------------------------------------------------------
    misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

    if args.eval:
        preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
        test_stats = final_test(data_loader=data_loader_test, model=model, device=device, file=preds_file, args=args)
        if args.distributed:
            torch.distributed.barrier()
        if global_rank == 0:
            print("Start merging results...")
            final_top1, final_top5 = merge(args.output_dir, num_tasks, is_hmdb=args.data_set == 'HMDB51')
            print(f"Accuracy of the network on the {len(dataset_test)} test videos: Top-1: {final_top1:.2f}%, Top-5: {final_top5:.2f}%")
            log_stats = {'Final top-1': final_top1, 'Final Top-5': final_top5}
            if args.output_dir and misc.is_main_process():
                with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")
        exit(0)

    print(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    max_accuracy = 0.0

    # ---------------------------------------------------------------------------------------------------
    # STEP 9: epoch loop.
    #   train_one_epoch  builds the grid + 8 frames per video, forward, loss, backward, lr schedule
    #   save_model       every --save_freq epochs and after the last one
    #   evaluate         single-view test on the val set. "Max accuracy" is the best of these; for HMDB51
    #                    and Diving-48 the val set is the test set, so it is not a reportable number.
    # ---------------------------------------------------------------------------------------------------
    for epoch in range(args.start_epoch, args.epochs):
        if args.distributed:
            data_loader_train.sampler.set_epoch(epoch)
        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch, loss_scaler,
            max_norm=None,
            log_writer=log_writer,
            args=args
        )

        # a checkpoint holds the full CLIP weights (~600 MB), so keep only a few of them
        if args.output_dir and ((epoch + 1) % args.save_freq == 0 or epoch + 1 == args.epochs):
            misc.save_model(
                args=args, model=model, model_without_ddp=model_without_ddp, optimizer=optimizer,
                loss_scaler=loss_scaler, epoch=epoch)

        test_stats = evaluate(data_loader_val, model, device, args=args)
        print(f"Accuracy of the network on the {len(dataset_val)} test images: {test_stats['acc1']:.1f}%")
        max_accuracy = max(max_accuracy, test_stats["acc1"])
        print(f'Max accuracy: {max_accuracy:.2f}%')

        if log_writer is not None:
            log_writer.add_scalar('perf/test_acc1', test_stats['acc1'], epoch)
            log_writer.add_scalar('perf/test_acc5', test_stats['acc5'], epoch)
            log_writer.add_scalar('perf/test_loss', test_stats['loss'], epoch)

        log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                        **{f'test_{k}': v for k, v in test_stats.items()},
                        'epoch': epoch,
                        'n_parameters': n_parameters}

        if args.output_dir and misc.is_main_process():
            if log_writer is not None:
                log_writer.flush()
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    # ---------------------------------------------------------------------------------------------------
    # STEP 10: final test, with the model from the last epoch. final_test scores every view
    # (HMDB51: 1,530 videos x 6 views = 9,180) and writes the scores to <output_dir>/0.txt; merge averages
    # the views of each video and takes the top class. Its "Top-1" line is the number we report.
    # ---------------------------------------------------------------------------------------------------
    preds_file = os.path.join(args.output_dir, str(global_rank) + '.txt')
    test_stats = final_test(data_loader_test, model, device, preds_file, args)
    if args.distributed:
        torch.distributed.barrier()
    if global_rank == 0:
        print("Start merging results...")
        final_top1, final_top5 = merge(args.output_dir, num_tasks, is_hmdb=args.data_set == 'HMDB51')
        print(f"Accuracy of the network on the {len(dataset_test)} test videos: Top-1: {final_top1:.2f}%, Top-5: {final_top5:.2f}%")
        log_stats = {'Final top-1': final_top1, 'Final Top-5': final_top5}
        if args.output_dir and misc.is_main_process():
            with open(os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8") as f:
                f.write(json.dumps(log_stats) + "\n")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))


if __name__ == '__main__':
    # STEP 1: read the command-line settings, create the output folder, run main()
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
