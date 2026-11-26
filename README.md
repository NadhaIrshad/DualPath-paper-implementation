# DualPath: reproduction and extensions

A reimplementation of **Dual-path Adaptation from Image to Video Transformers** (Park, Lee and Sohn, CVPR 2023,
[paper](https://arxiv.org/abs/2303.09857), [original code](https://github.com/park-jungin/DualPath)) on HMDB51 and
Diving-48. It starts from the released code, fixes the faults that stopped its temporal path from working, and adds
extensions that make the model use motion.

EN4554 Paper Implementation Project, Team VStar.

## Main results

HMDB51, CLIP ViT-B/16, final epoch, 6-view test (2 clips × 3 crops). Split 1, seed 0 unless stated.

| Setup | Split 1 top-1 | Split 1 top-5 | 3-split mean top-1 |
| --- | --- | --- | --- |
| Paper (reported) | – | – | 75.6 |
| Released code (`--adapter dualpath-paper`) | 64.18 | – | 62.03 |
| + our two fixes (`--adapter dualpath-res --temporal_pos clip+sin`) | 64.64 | 91.05 | 63.01 |
| + the paper's frame sampling (`--sampling_rate 8 --temporal_sampling fixed`) | **67.78** | 91.50 | not run yet |

Extensions, on top of the last row:

| Model | Top-1 | Top-5 | Flags |
| --- | --- | --- | --- |
| Baseline (fixes + Table A1 sampling) | 67.78 | 91.50 | – |
| Temporal auxiliary loss | 67.84 | 92.09 | `--temporal_loss_weight 0.5` |
| Frame differences (B) | 67.91 | 91.90 | `--temporal_input diff` |
| Lateral connections (A) | 68.04 | 91.76 | `--lateral t2s` |
| **Frame differences + lateral connections** | **69.02** | 91.96 | `--temporal_input diff --lateral t2s` |
| + arrow-of-time head (D) | 68.10 | 92.29 | `--temporal_input diff --lateral t2s --arrow_weight 0.5` |

Seed-to-seed noise is about ±0.5–1 point, so only frame differences + lateral connections is clearly above the
baseline, and only just. Diving-48 (1×1 view, 15 epochs, Table A1 settings): A+B+D 29.48 / 63.65; the matching
baseline is still to be run.

HMDB51 has no separate validation set: `val.csv` is the test list. The per-epoch "Max accuracy" in the logs is
therefore picked on the test set and is not reported; only the final 6-view result is.

## What we found

1. **The temporal path output a constant.** The paper's serial adapters (Eq. 4/9) have no skip connection and start
   at zero, so nothing passes through. Fix: `--adapter dualpath-res` adds the frozen layer's output back.
2. **The temporal position encoding drowned the image.** The fixed sine/cosine frame-index encoding has norm 19.6
   against 14.3 for the patch tokens; a linear probe on the temporal feature fell from 55% to 11%. Fix:
   `--temporal_pos clip+sin` uses CLIP's position embedding plus the sine term times a learnable scale (starts at 0.05).
3. **The training frame sampling differs from the paper.** The code picks a random frame gap from {1, 2, 4, 8} per
   video; Table A1 uses a fixed gap of 8 (16 frames ≈ 4 s). Fix: `--sampling_rate 8 --temporal_sampling fixed`,
   +3.1 points on split 1.
4. **The temporal path ignores frame order** ("bag of poses"). Reversing or shuffling the grid frames costs 0.3
   points; removing all motion costs 3.9 (`tools/temporal_test.py`). With frame differences + lateral connections,
   removing motion costs 11.5 points: the first model that depends on motion. The arrow-of-time head (D) makes
   reversal cost 7.1 points on the order-dependent classes, against 1.9 before.

## Setup

Tested with Python 3.10, PyTorch 2.5.1 (CUDA 12.1), torchvision 0.20.1, timm 0.9.16, decord 0.6.0, plus numpy, pandas,
easydict, ftfy, regex, opencv-python and tensorboard. Training uses one GPU (about 1 h per HMDB51 run on an RTX 4090).

```bash
conda create -n dualpath python=3.10
conda activate dualpath
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install timm==0.9.16 decord easydict pandas ftfy regex opencv-python tensorboard
```

The CLIP ViT-B/16 weights are downloaded automatically on first use (to `~/.cache/clip`).

## Data

**HMDB51.** Extract the videos (one folder per class) and the official split files, then:

```bash
python tools/prepare_hmdb51.py --raw <folder with class folders> --splits <folder with *_test_split*.txt> --out data/hmdb51
```

This writes `data/hmdb51/split{1,2,3}/{train,val,test}.csv` (rows of `video.avi,label`), a `videos` folder of
symlinks, and `classes.txt`.

**Diving-48.** Put `Diving48_train.json`, `Diving48_test.json`, `Diving48_vocab.json` and the `rgb/` videos in
`data/diving48/raw`, then:

```bash
python tools/prepare_diving48.py --raw data/diving48/raw --out data/diving48
```

## Training and testing

`main_clip.py` trains, tests after every epoch (single view) and runs the final multi-view test at the end. The
default flags reproduce the **released** code; our runs pass the fixes explicitly.

Baseline (fixes + the paper's sampling), HMDB51 split 1:

```bash
CUDA_VISIBLE_DEVICES=0 python main_clip.py --data_set HMDB51 --data_path data/hmdb51/split1 \
    --output_dir runs/hmdb_s1_a1 --batch_size 16 --accum_iter 8 --epochs 50 --warmup_epochs 3 \
    --lr 1e-4 --weight_decay 0.02 --sampling_rate 8 --temporal_sampling fixed \
    --test_num_segment 2 --test_num_crop 3 --adapter dualpath-res --temporal_pos clip+sin --num_workers 12
```

Add the extension flags from the table above for the other models. Diving-48 (Table A1: lr 3e-4, weight decay 0.03;
erasing off and 1×1 test views are set automatically):

```bash
CUDA_VISIBLE_DEVICES=0 python main_clip.py --data_set Diving48 --data_path data/diving48 \
    --output_dir runs/dive_a1 --batch_size 16 --accum_iter 8 --epochs 15 --warmup_epochs 2 \
    --lr 3e-4 --weight_decay 0.03 --sampling_rate 8 --temporal_sampling fixed \
    --adapter dualpath-res --temporal_pos clip+sin --num_workers 12
```

The reported number is the last line of the log:
`Accuracy of the network on the 9180 test videos: Top-1: ...` (1,530 videos × 6 views).
To test a saved checkpoint only, add `--resume runs/<run>/checkpoint-49.pth --eval`.

Settings worth knowing:

| Flag | Meaning |
| --- | --- |
| `--adapter` | `w-adapter` (released default), `dualpath-paper` (paper equations), `dualpath-res` (our fix 1) |
| `--temporal_pos` | `code` (released), `clip`, `clip+sin` (our fix 2) |
| `--sampling_rate`, `--temporal_sampling` | frame gap; `random_rate` (released, random gap in training) or `fixed` |
| `--reprob` | random-erasing probability; default is the dataset's value (HMDB51 0.5, Diving-48 0). Pass `0` to turn it off |
| `--temporal_input` | `rgb` (default) or `diff` (frame differences, extension B) |
| `--lateral`, `--lateral_blocks` | temporal-to-spatial connections (extension A), default blocks 3,6,9 |
| `--temporal_loss_weight` | auxiliary classifier on the temporal feature |
| `--arrow_weight` | arrow-of-time head (extension D) |

## Analysis tools

| Tool | What it does |
| --- | --- |
| `tools/temporal_test.py` | Frame-order test: normal / reversed / shuffled / static grid, overall and on order-dependent classes |
| `tools/class_report.py` | Per-class accuracy and confusions from a run's saved predictions (no GPU) |
| `tools/explain_prediction.py` | Renders an MP4 showing how one video is classified, with attention maps |
| `tools/attn_figure.py` | Paper Fig. A1-style attention stills |
| `tools/path_contribution.py`, `tools/linear_probe.py` | How much each path contributes; linear probes on the features |
| `tools/test_lateral.py` | Checks that extension A starts exactly at the baseline |
| `infer_video.py` | Classify a single video with a checkpoint |
| `dualpath_flow.py` | The DualPath forward pass condensed into one file, printing tensor shapes (for reading, not training) |

## Code layout

| File | Role |
| --- | --- |
| `main_clip.py` | Entry point: settings, datasets, model, optimizer, epoch loop, final test |
| `engine_finetune_clip.py` | Per batch: builds the 4×4 grid + 8 frames, forward, losses, backward; final test and view merging |
| `datasets/kinetics.py` | Video loading, frame sampling and augmentation (adapted from VideoMAE) |
| `CLIP_custom/clip/model.py` | CLIP ViT with the DualPath adapters and position encodings |
| `CLIP_custom/clip/lateral.py`, `arrow.py`, `temporal_input.py` | Extensions A, D and B |

`main_clip.py`, `engine_finetune_clip.py` and `datasets/kinetics.py` have step-by-step comments.

## Known issues in the released code

These are documented in comments and left unchanged so results stay comparable:

- In 20% of training clips, the "grayscale" augmentation blends frames 0–2 instead of removing colour, because it
  receives the clip in the wrong layout (`datasets/kinetics.py`, `spatial_sampling`).
- Colour jitter is called with zero strength and does nothing.
- Inputs are normalised with ImageNet statistics, not CLIP's (inherited from the VideoMAE pipeline).
- The test crops and clips are spaced with `/ n` instead of `/ (n - 1)`, so the right edge and the end of a video
  are never tested.
- `compute_video_hmdb` counts a video as correct if its line fails to parse (never happens in normal runs).

## Acknowledgements

Built on the [DualPath](https://github.com/park-jungin/DualPath) release, [CLIP](https://github.com/openai/CLIP),
[VideoMAE](https://github.com/MCG-NJU/VideoMAE) and [MAE](https://github.com/facebookresearch/mae).
